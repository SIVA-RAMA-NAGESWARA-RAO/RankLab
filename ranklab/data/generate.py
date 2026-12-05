"""Synthetic job-marketplace dataset generator.

Writes ``users.jsonl``, ``jobs.jsonl``, ``interactions.jsonl`` and ``meta.json``.

Design (see README "Data" for the long version)
------------------------------------------------
* 8 job families with overlapping skill vocabularies (python is shared by backend / data
  eng / ML, ...), 10 cities, 5 seniority levels, 3 company sizes.
* Jobs are posted over a 160-day window and live 25-50 days, so the *active* catalogue
  at any day is ~1.2k jobs (recency matters, new jobs keep arriving -> item cold start).
* Users sign up over time (some only in the test window -> user cold start).
* Interactions are *impressions with feedback* (skip / click / apply). What a user is
  shown is produced by a weak "legacy" exposure policy (40% popularity-biased, 35%
  same-family, 25% uniform) and the feedback is drawn from a hidden utility:

      skill Jaccard + location fit + seniority fit + job recency + job quality
      + hidden user taste (secondary family, company size) + logistic noise

  The hidden taste terms are *not* exported in users.jsonl; they can only be inferred
  from interaction history, which is what gives history features real signal.
* The split is purely temporal (see ``meta.json``): train < day 84 <= val < day 102 <= test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FAMILIES: dict[str, dict] = {
    "backend": dict(
        titles=["Backend Engineer", "Platform Engineer", "API Developer"],
        skills=["python", "java", "go", "nodejs", "sql", "postgres", "redis", "kafka", "rest", "grpc",
                "microservices", "docker", "aws", "git"],
        blurb="You will design services, own APIs and keep latency low at scale.",
    ),
    "frontend": dict(
        titles=["Frontend Engineer", "UI Engineer", "Web Developer"],
        skills=["javascript", "typescript", "react", "vue", "css", "html", "nextjs", "webpack", "graphql",
                "testing", "accessibility", "figma", "rest", "git"],
        blurb="You will build fast, accessible interfaces used by thousands of people.",
    ),
    "data_engineering": dict(
        titles=["Data Engineer", "Analytics Engineer", "ETL Developer"],
        skills=["python", "sql", "spark", "airflow", "kafka", "dbt", "snowflake", "bigquery", "etl", "scala",
                "aws", "docker", "postgres", "data_modeling"],
        blurb="You will build reliable pipelines and data models that analysts trust.",
    ),
    "machine_learning": dict(
        titles=["Machine Learning Engineer", "Data Scientist", "Applied Scientist"],
        skills=["python", "pytorch", "tensorflow", "scikit_learn", "nlp", "computer_vision", "statistics",
                "mlops", "pandas", "sql", "feature_engineering", "recommender_systems", "experimentation",
                "spark"],
        blurb="You will train, evaluate and ship models that move product metrics.",
    ),
    "devops": dict(
        titles=["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer"],
        skills=["kubernetes", "docker", "terraform", "aws", "gcp", "ansible", "ci_cd", "linux", "prometheus",
                "grafana", "bash", "python", "networking", "security"],
        blurb="You will automate infrastructure and keep production healthy.",
    ),
    "mobile": dict(
        titles=["Mobile Engineer", "iOS Developer", "Android Developer"],
        skills=["swift", "kotlin", "ios", "android", "react_native", "flutter", "objective_c", "java",
                "firebase", "rest", "testing", "git", "ui_design", "mobile_ci"],
        blurb="You will ship polished native apps to millions of devices.",
    ),
    "security": dict(
        titles=["Security Engineer", "AppSec Engineer", "Security Analyst"],
        skills=["security", "pentesting", "owasp", "siem", "cryptography", "networking", "linux", "python",
                "incident_response", "cloud_security", "iam", "threat_modeling", "aws", "bash"],
        blurb="You will find weaknesses before attackers do and harden our systems.",
    ),
    "product_design": dict(
        titles=["Product Designer", "UX Designer", "UI/UX Designer"],
        skills=["figma", "ux_research", "prototyping", "design_systems", "ui_design", "accessibility",
                "user_testing", "wireframing", "css", "html", "interaction_design", "visual_design",
                "sketch", "storytelling"],
        blurb="You will shape how customers experience the product from idea to pixels.",
    ),
}
COMMON = ["communication", "agile", "teamwork", "problem_solving", "documentation", "mentoring", "ownership"]
FAMILY_P = np.array([0.22, 0.16, 0.12, 0.10, 0.12, 0.10, 0.08, 0.10])
CITIES = ["London", "Berlin", "Amsterdam", "Paris", "Madrid", "Dublin", "Stockholm", "Warsaw", "Lisbon", "Zurich"]
CITY_P = np.array([0.22, 0.18, 0.12, 0.12, 0.08, 0.08, 0.06, 0.06, 0.05, 0.03])
SENIORITY_PREFIX = ["Intern", "Junior", "", "Senior", "Lead"]
SENIORITY_P = np.array([0.05, 0.25, 0.35, 0.25, 0.10])
YEARS = [0, 1, 3, 6, 10]
SIZE_WORDS = ["early-stage startup", "mid-sized", "large enterprise"]
BASE_DATE = np.datetime64("2025-01-01T00:00:00")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate(x: np.ndarray, target: float) -> float:
    """Offset b such that mean(sigmoid(x - b)) == target (bisection)."""
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _sigmoid(x - mid).mean() > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate(
    out_dir: str | Path = "data",
    n_users: int = 2000,
    n_jobs: int = 5000,
    n_interactions: int = 200_000,
    seed: int = 7,
    n_days: int = 120,
    verbose: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fam_names = list(FAMILIES)
    n_fam = len(fam_names)
    all_skills = sorted({s for f in FAMILIES.values() for s in f["skills"]} | set(COMMON))
    sk_idx = {s: i for i, s in enumerate(all_skills)}

    # ------------------------------------------------------------------ jobs
    j_fam = rng.choice(n_fam, size=n_jobs, p=FAMILY_P)
    j_city = rng.choice(len(CITIES), size=n_jobs, p=CITY_P)
    j_remote = rng.random(n_jobs) < 0.25
    j_sen = rng.choice(5, size=n_jobs, p=SENIORITY_P)
    j_size = rng.choice(3, size=n_jobs, p=[0.3, 0.4, 0.3])
    j_quality = rng.normal(0, 1, n_jobs)
    j_posted = rng.integers(-40, n_days, n_jobs)
    j_expires = j_posted + rng.integers(25, 51, n_jobs)

    jobs, J = [], np.zeros((n_jobs, len(all_skills)), dtype=bool)
    for j in range(n_jobs):
        fam = FAMILIES[fam_names[j_fam[j]]]
        core = list(rng.choice(fam["skills"], size=int(rng.integers(5, 9)), replace=False))
        extra = list(rng.choice(COMMON, size=int(rng.integers(0, 3)), replace=False))
        skills = sorted(set(core + extra))
        J[j, [sk_idx[s] for s in skills]] = True
        base = fam["titles"][int(rng.integers(0, len(fam["titles"])))]
        title = f"{SENIORITY_PREFIX[j_sen[j]]} {base}".strip()
        desc = (
            f"{title} at a {SIZE_WORDS[j_size[j]]} company based in {CITIES[j_city[j]]}"
            f"{', remote friendly' if j_remote[j] else ''}. "
            f"You will work with {' '.join(skills)}. {fam['blurb']}"
        )
        jobs.append(dict(
            job_id=f"j{j:05d}", title=title, description=desc, skills=skills, city=CITIES[j_city[j]],
            remote=bool(j_remote[j]), seniority=int(j_sen[j]), company_size=int(j_size[j]),
            category=fam_names[j_fam[j]], posted_day=int(j_posted[j]), expires_day=int(j_expires[j]),
        ))

    # ----------------------------------------------------------------- users
    u_fam = rng.choice(n_fam, size=n_users, p=FAMILY_P)
    has_sec = rng.random(n_users) < 0.35
    u_sec = np.where(has_sec, rng.integers(0, n_fam, n_users), -1)
    u_sec = np.where(u_sec == u_fam, -1, u_sec)
    u_city = rng.choice(len(CITIES), size=n_users, p=CITY_P)
    u_open = rng.random(n_users) < 0.6
    u_sen = rng.choice(5, size=n_users, p=SENIORITY_P)
    u_pref_size = rng.integers(0, 3, n_users)  # hidden taste
    u_weight = rng.lognormal(0, 0.6, n_users)
    bucket = rng.choice(4, size=n_users, p=[0.60, 0.25, 0.08, 0.07])
    lo_hi = [(0, 30), (30, int(0.7 * n_days)), (int(0.7 * n_days), int(0.85 * n_days)), (int(0.85 * n_days), n_days)]
    u_signup = np.array([rng.integers(*lo_hi[b]) for b in bucket])

    users, U = [], np.zeros((n_users, len(all_skills)), dtype=bool)
    for u in range(n_users):
        fam = FAMILIES[fam_names[u_fam[u]]]
        core = list(rng.choice(fam["skills"], size=int(rng.integers(5, 10)), replace=False))
        extra = list(rng.choice(COMMON, size=int(rng.integers(1, 4)), replace=False))
        sec = []
        if u_sec[u] >= 0:  # only 0-2 secondary skills are visible on the profile
            sec = list(rng.choice(FAMILIES[fam_names[u_sec[u]]]["skills"], size=int(rng.integers(0, 3)), replace=False))
        skills = sorted(set(core + extra + sec))
        U[u, [sk_idx[s] for s in skills]] = True
        base = fam["titles"][int(rng.integers(0, len(fam["titles"])))]
        users.append(dict(
            user_id=f"u{u:04d}", headline=f"{SENIORITY_PREFIX[u_sen[u]]} {base}".strip(), skills=skills,
            city=CITIES[u_city[u]], open_to_remote=bool(u_open[u]), seniority=int(u_sen[u]),
            years_experience=int(max(0, YEARS[u_sen[u]] + rng.integers(-1, 3))), signup_day=int(u_signup[u]),
        ))

    # ------------------------------------------------------- exposure events
    span = n_days - u_signup
    lam = u_weight * span
    n_ev = rng.multinomial(n_interactions, lam / lam.sum())
    ev_user = np.repeat(np.arange(n_users), n_ev)
    ev_day = u_signup[ev_user] + np.floor(rng.random(len(ev_user)) * span[ev_user]).astype(int)
    order = np.argsort(ev_day, kind="stable")
    ev_user, ev_day = ev_user[order], ev_day[order]
    E = len(ev_user)

    ev_job = np.empty(E, dtype=int)
    bounds = np.searchsorted(ev_day, np.arange(n_days + 1))
    for d in range(n_days):
        lo, hi = bounds[d], bounds[d + 1]
        if hi == lo:
            continue
        act = np.flatnonzero((j_posted <= d) & (j_expires > d))
        n = hi - lo
        pol = rng.choice(3, size=n, p=[0.40, 0.35, 0.25])
        pick = rng.choice(act, size=n)  # uniform (policy 2)
        w = np.exp(0.9 * j_quality[act])
        w /= w.sum()
        m0 = pol == 0
        pick[m0] = rng.choice(act, size=int(m0.sum()), p=w)
        m1 = np.flatnonzero(pol == 1)
        uf = u_fam[ev_user[lo:hi]]
        for f in range(n_fam):
            mm = m1[uf[m1] == f]
            pool = act[j_fam[act] == f]
            if mm.size and pool.size:
                pick[mm] = rng.choice(pool, size=mm.size)
        ev_job[lo:hi] = pick

    # --------------------------------------------------- hidden utility -> feedback
    inter = (U[ev_user] & J[ev_job]).sum(1)
    union = U[ev_user].sum(1) + J[ev_job].sum(1) - inter
    jac = inter / np.maximum(union, 1)
    same_city = u_city[ev_user] == j_city[ev_job]
    remote = j_remote[ev_job]
    open_ = u_open[ev_user]
    loc = np.where(~remote & same_city, 1.0, np.where(remote & open_, 0.8, np.where(remote, -0.2, -1.5)))
    sen = -0.8 * np.abs(u_sen[ev_user] - j_sen[ev_job])
    age = ev_day - j_posted[ev_job]
    rec = 1.2 * np.exp(-age / 12.0)
    qual = 0.6 * j_quality[ev_job]
    sec_boost = 1.0 * (j_fam[ev_job] == u_sec[ev_user])
    size_boost = 0.8 * (j_size[ev_job] == u_pref_size[ev_user])
    util = 7.0 * jac + loc + sen + rec + qual + sec_boost + size_boost + rng.logistic(0, 0.6, E)

    b_click = _calibrate(util, 0.12)
    clicked = rng.random(E) < _sigmoid(util - b_click)
    b_apply = _calibrate(util[clicked], 0.25) if clicked.any() else 0.0
    applied = clicked & (rng.random(E) < _sigmoid(1.3 * (util - b_apply)))
    action = np.where(applied, "apply", np.where(clicked, "click", "skip"))

    secs = rng.integers(0, 86400, E)
    final = np.argsort(ev_day.astype(np.int64) * 86400 + secs, kind="stable")
    ts = (BASE_DATE + ev_day.astype("timedelta64[D]") + secs.astype("timedelta64[s]")).astype(str)

    # ----------------------------------------------------------------- write
    def dump(name: str, rows) -> None:
        with open(out / name, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    dump("users.jsonl", users)
    dump("jobs.jsonl", jobs)
    dump("interactions.jsonl", (
        dict(interaction_id=f"i{k:06d}", user_id=users[ev_user[i]]["user_id"], job_id=jobs[ev_job[i]]["job_id"],
             action=str(action[i]), ts=str(ts[i]), day=int(ev_day[i]))
        for k, i in enumerate(final)
    ))
    meta = dict(
        seed=seed, n_users=n_users, n_jobs=n_jobs, n_interactions=int(E), n_days=n_days,
        train_end=int(round(0.70 * n_days)), val_end=int(round(0.85 * n_days)), base_date=str(BASE_DATE),
        click_rate=float((action != "skip").mean()), apply_rate=float((action == "apply").mean()),
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"[generate] {n_users} users, {n_jobs} jobs, {E} interactions -> {out}/")
        print(f"[generate] click+apply rate {meta['click_rate']:.3f}, apply rate {meta['apply_rate']:.3f}")
        print(f"[generate] split: train days [0,{meta['train_end']}), val [{meta['train_end']},{meta['val_end']}), "
              f"test [{meta['val_end']},{n_days})")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data")
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=5000)
    ap.add_argument("--interactions", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(a.out, a.users, a.jobs, a.interactions, a.seed)
