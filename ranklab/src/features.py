"""Feature engineering for the (user, job, day) ranking problem.

Leakage rule: every feature for a session on day ``d`` is computed *as of* day ``d`` - popularity counters
and user-history aggregates only use interactions with ``day < d``. Static attributes (skills, city, ...)
are profile data known at request time. Hidden generator state (user taste, job quality) is never exported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Dataset
from .retrieval import HybridRetriever, Retrieval, tokenize

FEATURE_GROUPS: dict[str, list[str]] = {
    "skills": ["jaccard", "skill_overlap"],
    "location": ["loc_match", "same_city", "job_remote"],
    "seniority": ["seniority_diff", "seniority_abs_diff"],
    "recency": ["job_age", "days_to_expiry", "recency"],
    "popularity": ["pop_14", "pop_all", "job_ctr", "job_impr"],
    "embedding": ["emb_sim"],
    "retrieval": ["bm25", "rrf"],
    "history": ["hist_n_pos", "hist_n_impr", "hist_ctr", "hist_apply_rate", "hist_cat_affinity",
                "hist_size_affinity", "hist_city_affinity", "hist_sen_gap", "hist_skill_sim", "hist_emb_sim"],
    "user": ["user_tenure"],
}
FEATURE_COLUMNS: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]
POP_WINDOW = 14


# ----------------------------------------------------------------------------- pure feature functions
def jaccard(user_skills: np.ndarray, job_skills: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Jaccard similarity and raw overlap between one user's skill vector (S,) and jobs' skill matrix (n, S)."""
    user_skills = np.asarray(user_skills, dtype=bool)
    job_skills = np.asarray(job_skills, dtype=bool)
    inter = (job_skills & user_skills).sum(axis=1)
    union = user_skills.sum() + job_skills.sum(axis=1) - inter
    return inter / np.maximum(union, 1), inter


def location_match(user_city: int, user_open: bool, job_city: np.ndarray, job_remote: np.ndarray):
    """1.0 on-site in the user's city, 0.5 remote & user open to remote, 0.0 remote & not open, -1.0 otherwise."""
    job_city, job_remote = np.asarray(job_city), np.asarray(job_remote, dtype=bool)
    same = job_city == user_city
    remote_score = 0.5 if user_open else 0.0
    loc = np.where(~job_remote & same, 1.0, np.where(job_remote, remote_score, -1.0))
    return loc, same.astype(float)


def seniority_features(user_sen: int, job_sen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = np.asarray(job_sen, dtype=float) - user_sen
    return diff, np.abs(diff)


def recency_decay(age_days: np.ndarray, tau: float = 14.0) -> np.ndarray:
    return np.exp(-np.clip(np.asarray(age_days, dtype=float), 0, None) / tau)


def _affinity(codes_hist: np.ndarray, w: np.ndarray, codes_cand: np.ndarray, size: int) -> np.ndarray:
    total = w.sum()
    if total <= 0:
        return np.full(len(codes_cand), np.nan)
    return (np.bincount(codes_hist, weights=w, minlength=size) / total)[codes_cand]


# ----------------------------------------------------------------------------------- data structures
@dataclass
class UserState:
    user: int
    day: int
    n_impr: int = 0
    n_pos: int = 0
    n_apply: int = 0
    pos_jobs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    pos_w: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    hist_emb: np.ndarray | None = None
    hist_skill: np.ndarray | None = None


@dataclass
class Session:
    """One (user, day): the impressions shown with their feedback labels (0 skip / 1 click / 2 apply)."""
    user: int
    day: int
    jobs: np.ndarray
    labels: np.ndarray

    def truth(self) -> dict[int, int]:
        t: dict[int, int] = {}
        for j, y in zip(self.jobs.tolist(), self.labels.tolist()):
            if y > 0:
                t[j] = max(t.get(j, 0), y)
        return t


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


class FeatureStore:
    def __init__(self, ds: Dataset, user_emb: np.ndarray, job_emb: np.ndarray):
        self.ds, self.user_emb, self.job_emb = ds, user_emb, job_emb
        users, jobs, inter = ds.users, ds.jobs, ds.inter
        self.n_users, self.n_jobs, self.n_days = len(users), len(jobs), ds.n_days
        self.user_ids, self.job_ids = users.user_id.to_numpy(), jobs.job_id.to_numpy()
        self.u_index = {u: i for i, u in enumerate(self.user_ids)}
        self.j_index = {j: i for i, j in enumerate(self.job_ids)}

        vocab = sorted({s for l in users.skills for s in l} | {s for l in jobs.skills for s in l})
        self.skill_vocab = np.array(vocab)
        sk = {s: i for i, s in enumerate(vocab)}
        self.U_sk = np.zeros((self.n_users, len(vocab)), dtype=bool)
        self.J_sk = np.zeros((self.n_jobs, len(vocab)), dtype=bool)
        for i, l in enumerate(users.skills):
            self.U_sk[i, [sk[s] for s in l]] = True
        for i, l in enumerate(jobs.skills):
            self.J_sk[i, [sk[s] for s in l]] = True
        self.J_sk_f = self.J_sk.astype(np.float32)
        self.J_norm = np.sqrt(np.maximum(self.J_sk.sum(1), 1)).astype(np.float32)

        cities = sorted(set(users.city) | set(jobs.city))
        cmap = {c: i for i, c in enumerate(cities)}
        self.n_cities = len(cities)
        self.u_city = users.city.map(cmap).to_numpy()
        self.j_city = jobs.city.map(cmap).to_numpy()
        self.u_sen, self.j_sen = users.seniority.to_numpy(), jobs.seniority.to_numpy()
        self.u_open = users.open_to_remote.to_numpy(dtype=bool)
        self.u_signup = users.signup_day.to_numpy()
        self.j_remote = jobs.remote.to_numpy(dtype=bool)
        self.j_size = jobs.company_size.to_numpy()
        self.j_cat, cats = pd.factorize(jobs.category)
        self.n_cats = len(cats)
        self.j_posted, self.j_expires = jobs.posted_day.to_numpy(), jobs.expires_day.to_numpy()
        self.u_tokens = {
            i: dict(pd.Series(tokenize(h) + list(s)).value_counts().astype(float))
            for i, (h, s) in enumerate(zip(users.headline, users.skills))
        }

        iu = inter.user_id.map(self.u_index).to_numpy()
        ij = inter.job_id.map(self.j_index).to_numpy()
        iday, iy = inter.day.to_numpy(), inter.label.to_numpy()
        self.i_user, self.i_job, self.i_day, self.i_label = iu, ij, iday, iy
        order = np.argsort(iu, kind="stable")  # input is chronological -> chronological within user
        self._hb = np.searchsorted(iu[order], np.arange(self.n_users + 1))
        self._hd, self._hj, self._hy = iday[order], ij[order], iy[order]

        pop_day = np.zeros((self.n_days, self.n_jobs), dtype=np.float32)
        imp_day = np.zeros_like(pop_day)
        np.add.at(pop_day, (iday, ij), iy)
        np.add.at(imp_day, (iday, ij), 1.0)
        self.pop_cum = np.zeros((self.n_days + 1, self.n_jobs), dtype=np.float32)
        self.imp_cum = np.zeros_like(self.pop_cum)
        self.pop_cum[1:] = np.cumsum(pop_day, axis=0)
        self.imp_cum[1:] = np.cumsum(imp_day, axis=0)

    # ------------------------------------------------------------------------------------ state/query
    def popularity(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        """(weighted positives in the last POP_WINDOW days, all-time weighted positives), as of ``day``."""
        d = int(np.clip(day, 0, self.n_days))
        return self.pop_cum[d] - self.pop_cum[max(d - POP_WINDOW, 0)], self.pop_cum[d]

    def user_state(self, u: int, day: int) -> UserState:
        a, b = self._hb[u], self._hb[u + 1]
        n = int(np.searchsorted(self._hd[a:b], day, side="left"))  # strictly before ``day``
        j, y = self._hj[a:a + n], self._hy[a:a + n]
        pos = y > 0
        st = UserState(user=u, day=day, n_impr=n, n_pos=int(pos.sum()), n_apply=int((y == 2).sum()),
                       pos_jobs=j[pos], pos_w=y[pos].astype(np.float32))
        if st.n_pos:
            st.hist_emb = _unit((self.job_emb[st.pos_jobs] * st.pos_w[:, None]).sum(0))
            st.hist_skill = _unit((self.J_sk_f[st.pos_jobs] * st.pos_w[:, None]).sum(0))
        return st

    def build_query(self, u: int, st: UserState) -> tuple[dict[str, float], np.ndarray]:
        """Retrieval query: profile (+ top history skills / history embedding when available)."""
        tokens = dict(self.u_tokens[u])
        vec = self.user_emb[u].astype(np.float32)
        if st.hist_skill is not None:
            for i in np.argsort(-st.hist_skill)[:5]:
                if st.hist_skill[i] > 0:
                    t = str(self.skill_vocab[i])
                    tokens[t] = tokens.get(t, 0.0) + 0.5
        if st.hist_emb is not None:
            vec = _unit(vec + 0.7 * st.hist_emb)
        return tokens, vec

    # ------------------------------------------------------------------------------------- features
    def features(self, st: UserState, cand: np.ndarray, ret: Retrieval) -> np.ndarray:
        u, day, n = st.user, st.day, len(cand)
        f: dict[str, np.ndarray] = {}
        f["jaccard"], f["skill_overlap"] = jaccard(self.U_sk[u], self.J_sk[cand])
        f["loc_match"], f["same_city"] = location_match(self.u_city[u], self.u_open[u], self.j_city[cand], self.j_remote[cand])
        f["job_remote"] = self.j_remote[cand].astype(float)
        f["seniority_diff"], f["seniority_abs_diff"] = seniority_features(self.u_sen[u], self.j_sen[cand])
        age = day - self.j_posted[cand]
        f["job_age"], f["days_to_expiry"], f["recency"] = age, self.j_expires[cand] - day, recency_decay(age)
        p14, pall = self.popularity(day)
        d = int(np.clip(day, 0, self.n_days))
        impr = self.imp_cum[d][cand]
        f["pop_14"], f["pop_all"], f["job_impr"] = p14[cand], pall[cand], impr
        f["job_ctr"] = (pall[cand] + 0.2 * 10) / (impr + 10)
        f["emb_sim"] = self.job_emb[cand] @ self.user_emb[u]
        f["bm25"], f["rrf"] = ret.bm25[cand], ret.rrf[cand]

        nan = np.full(n, np.nan)
        f["hist_n_pos"], f["hist_n_impr"] = np.full(n, st.n_pos, float), np.full(n, st.n_impr, float)
        f["hist_ctr"] = np.full(n, st.n_pos / st.n_impr) if st.n_impr else nan
        f["hist_apply_rate"] = np.full(n, st.n_apply / st.n_pos) if st.n_pos else nan
        if st.n_pos:
            pj, w = st.pos_jobs, st.pos_w
            f["hist_cat_affinity"] = _affinity(self.j_cat[pj], w, self.j_cat[cand], self.n_cats)
            f["hist_size_affinity"] = _affinity(self.j_size[pj], w, self.j_size[cand], 3)
            f["hist_city_affinity"] = _affinity(self.j_city[pj], w, self.j_city[cand], self.n_cities)
            f["hist_sen_gap"] = np.abs(self.j_sen[cand] - np.average(self.j_sen[pj], weights=w))
            f["hist_skill_sim"] = (self.J_sk_f[cand] @ st.hist_skill) / self.J_norm[cand]
            f["hist_emb_sim"] = self.job_emb[cand] @ st.hist_emb
        else:
            for c in FEATURE_GROUPS["history"][4:]:
                f[c] = nan
        f["user_tenure"] = np.full(n, day - self.u_signup[u], float)
        return np.column_stack([np.asarray(f[c], dtype=np.float32) for c in FEATURE_COLUMNS])

    # ------------------------------------------------------------------------------------ sessions
    def make_sessions(self, split: str, require_positive: bool = True, max_sessions: int | None = None,
                      seed: int = 0) -> list[Session]:
        lo, hi = self.ds.split_days(split)
        m = (self.i_day >= lo) & (self.i_day < hi)
        df = pd.DataFrame({"u": self.i_user[m], "d": self.i_day[m], "j": self.i_job[m], "y": self.i_label[m]})
        sessions = []
        for (u, d), g in df.groupby(["u", "d"], sort=True):
            if require_positive and g.y.max() == 0:
                continue
            sessions.append(Session(int(u), int(d), g.j.to_numpy(), g.y.to_numpy()))
        if max_sessions is not None and len(sessions) > max_sessions:
            keep = np.sort(np.random.default_rng(seed).choice(len(sessions), max_sessions, replace=False))
            sessions = [sessions[i] for i in keep]
        return sessions


def build_ranking_frame(store: FeatureStore, retriever: HybridRetriever, sessions: list[Session], top_k: int = 100,
                        include_impressions: bool = False) -> pd.DataFrame:
    """Candidate generation + features for each session -> long frame (one row per candidate).

    ``include_impressions`` (off by default) also appends the shown-but-not-retrieved jobs. The pipeline keeps it
    OFF: those rows are far more likely to be positive *and* have a low retrieval score, so the ranker learns a
    shortcut ("low rrf => positive") that does not exist at serving time, where only retrieved jobs are scored.
    """
    xs, metas = [], []
    for sid, s in enumerate(sessions):
        st = store.user_state(s.user, s.day)
        toks, qv = store.build_query(s.user, st)
        ret = retriever.retrieve(toks, qv, s.day)
        cand = ret.top(top_k)
        retrieved = np.ones(len(cand), dtype=bool)
        if include_impressions:
            extra = np.setdiff1d(s.jobs, cand)
            cand = np.concatenate([cand, extra])
            retrieved = np.concatenate([retrieved, np.zeros(len(extra), dtype=bool)])
        truth = {}
        for j, y in zip(s.jobs.tolist(), s.labels.tolist()):
            truth[j] = max(truth.get(j, 0), y)
        label = np.fromiter((truth.get(c, 0) for c in cand.tolist()), dtype=np.int32, count=len(cand))
        xs.append(store.features(st, cand, ret))
        metas.append(np.column_stack([np.full(len(cand), sid), np.full(len(cand), s.user), np.full(len(cand), s.day),
                                      cand, label, retrieved]))
    X = np.concatenate(xs)
    M = np.concatenate(metas)
    frame = pd.DataFrame(X, columns=FEATURE_COLUMNS)
    for i, c in enumerate(["session_id", "user_idx", "day", "job_idx", "label", "retrieved"]):
        frame[c] = M[:, i].astype(bool if c == "retrieved" else np.int64)
    return frame
