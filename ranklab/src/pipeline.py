"""End-to-end reproduction:  data -> embeddings -> retrieval -> features -> train -> offline eval -> report.

    python -m src.pipeline                      # full run (2k users / 5k jobs / 200k interactions, SBERT)
    python -m src.pipeline --small --embedder lsa --data-dir /tmp/d --artifacts-dir /tmp/a --reports-dir /tmp/r
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

from data.generate import generate

from .baselines import embedding_rankings, popularity_rankings
from .evaluate import bootstrap_ci, evaluate_rankings, paired_bootstrap_delta, summarize, METRICS
from .features import FEATURE_COLUMNS, FEATURE_GROUPS, FeatureStore, Session, build_ranking_frame
from .ranker import rank_sessions, score, train_ranker
from .report import write_report
from .system import META_FILE, MODEL_FILE, build_retriever
from .data import load_dataset
from .embeddings import build_embeddings

A, B, H, C = "A: Popularity (14d trending)", "B: Embedding cosine", "Hybrid retrieval (BM25+vector, RRF)", "Candidate: Hybrid + LambdaRank"


@dataclass
class Config:
    data_dir: str = "data"
    artifacts_dir: str = "artifacts"
    reports_dir: str = "reports"
    embedder: str = "sbert"
    n_users: int = 2000
    n_jobs: int = 5000
    n_interactions: int = 200_000
    seed: int = 7
    top_k: int = 300
    train_sessions: int = 8_000
    ablation: bool = True


def log(msg: str) -> None:
    print(f"[pipeline {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _ensure_data(cfg: Config) -> None:
    meta_path = Path(cfg.data_dir) / "meta.json"
    want = dict(seed=cfg.seed, n_users=cfg.n_users, n_jobs=cfg.n_jobs, n_interactions=cfg.n_interactions)
    if meta_path.exists() and all(Path(cfg.data_dir, f).exists() for f in ("users.jsonl", "jobs.jsonl", "interactions.jsonl")):
        have = json.loads(meta_path.read_text())
        if all(have.get(k) == v for k, v in want.items()):
            log(f"reusing dataset in {cfg.data_dir}/")
            return
    log("generating synthetic dataset")
    generate(cfg.data_dir, cfg.n_users, cfg.n_jobs, cfg.n_interactions, cfg.seed)


def _eval(rankings, truths) -> dict:
    per = evaluate_rankings(rankings, truths)
    return dict(per=per, mean=summarize(per), ci={m: bootstrap_ci(per[m]) for m in METRICS})


def _public(e: dict) -> dict:
    return dict(mean=e["mean"], ci=e["ci"])


def _retrieval_breakdown(store: FeatureStore, retriever, sessions: list[Session], truths, depth: int) -> dict:
    """BM25-only vs vector-only vs fused retrieval (top-``depth`` recall and rank quality)."""
    rk = {"BM25 only": [], "Vector only": [], "Hybrid (RRF)": []}
    for s in sessions:
        st = store.user_state(s.user, s.day)
        toks, qv = store.build_query(s.user, st)
        ret = retriever.retrieve(toks, qv, s.day)
        idx = np.flatnonzero(ret.active)
        rk["BM25 only"].append(idx[np.argsort(-ret.bm25[idx], kind="stable")[:depth]])
        rk["Vector only"].append(idx[np.argsort(-ret.vec[idx], kind="stable")[:depth]])
        rk["Hybrid (RRF)"].append(ret.top(depth))
    out = {}
    for name, r in rk.items():
        per = evaluate_rankings(r, truths, depth=depth)
        out[name] = dict(**summarize(per), **{f"recall@{depth}": float(np.mean([len(set(a) & set(t)) / len(t) for a, t in zip(r, truths)]))})
    return out


def run(cfg: Config) -> dict:
    t0 = time.time()
    Path(cfg.artifacts_dir).mkdir(parents=True, exist_ok=True)
    _ensure_data(cfg)

    log(f"loading data + building embeddings ({cfg.embedder})")
    ds = load_dataset(cfg.data_dir)
    u_emb, j_emb = build_embeddings(ds.users, ds.jobs, cfg.embedder, cache_dir=cfg.artifacts_dir)
    store = FeatureStore(ds, u_emb, j_emb)
    retriever = build_retriever(ds, store)

    tr_s = store.make_sessions("train", max_sessions=cfg.train_sessions, seed=cfg.seed)
    va_s = store.make_sessions("val")
    te_s = store.make_sessions("test")
    log(f"sessions  train={len(tr_s)} (sampled)  val={len(va_s)}  test={len(te_s)}")
    te_truth = [s.truth() for s in te_s]
    va_truth = [s.truth() for s in va_s]

    # ---------------------------------------------------------------- frames
    log("building ranking frames (retrieve top-%d + features)" % cfg.top_k)
    # train on exactly the candidate distribution served at test time (retrieved top-k only; see README)
    f_tr = build_ranking_frame(store, retriever, tr_s, cfg.top_k)
    f_va = build_ranking_frame(store, retriever, va_s, cfg.top_k)
    f_te = build_ranking_frame(store, retriever, te_s, cfg.top_k)
    log(f"rows  train={len(f_tr):,}  val={len(f_va):,}  test={len(f_te):,}")

    # ------------------------------------------------------------ train ranker
    log("training LightGBM LambdaRank")
    model = train_ranker(f_tr, f_va, seed=cfg.seed)
    best_it = int(model.best_iteration_ or model.n_estimators_)
    log(f"best_iteration={best_it}")
    joblib.dump(model, Path(cfg.artifacts_dir) / MODEL_FILE)
    (Path(cfg.artifacts_dir) / META_FILE).write_text(json.dumps(dict(
        embedder=cfg.embedder, features=FEATURE_COLUMNS, best_iteration=best_it, top_k=cfg.top_k, seed=cfg.seed), indent=2))

    # --------------------------------------------------------------- evaluate
    log("evaluating on the time-based test split")
    rankings = {
        A: popularity_rankings(store, retriever, te_s),
        B: embedding_rankings(store, retriever, te_s),
        H: rank_sessions(f_te, f_te["rrf"].to_numpy()),
        C: rank_sessions(f_te, score(model, f_te)),
    }
    main = {name: _eval(r, te_truth) for name, r in rankings.items()}
    best_base = max((A, B), key=lambda n: main[n]["mean"]["ndcg@10"])
    significance = {
        f"{C} vs {best_base}": paired_bootstrap_delta(main[C]["per"]["ndcg@10"], main[best_base]["per"]["ndcg@10"]),
        f"{C} vs {H}": paired_bootstrap_delta(main[C]["per"]["ndcg@10"], main[H]["per"]["ndcg@10"]),
    }
    val_candidate = summarize(evaluate_rankings(rank_sessions(f_va, score(model, f_va)), va_truth))

    retrieval = _retrieval_breakdown(store, retriever, te_s, te_truth, cfg.top_k)
    retrieval["_pipeline_recall"] = float(np.mean([len(set(r) & set(t)) / len(t) for r, t in zip(rankings[H], te_truth)]))

    # -------------------------------------------------------------- ablation
    ablation = {}
    if cfg.ablation:
        log("feature-group ablation (retrain without each group)")
        variants = {"all features": [], **{f"- {g}": FEATURE_GROUPS[g] for g in ("history", "popularity", "embedding", "retrieval")}}
        for name, drop in variants.items():
            feats = [c for c in FEATURE_COLUMNS if c not in drop]
            m = model if not drop else train_ranker(f_tr, f_va, feats, seed=cfg.seed)
            ablation[name] = summarize(evaluate_rankings(rank_sessions(f_te, score(m, f_te, feats)), te_truth))

    # ------------------------------------------------------------ cold start
    log("cold-start analysis")
    n_prior = np.array([store.user_state(s.user, s.day).n_pos for s in te_s])
    segs = {"cold (0 prior positives)": n_prior == 0, "warming (1-4)": (n_prior >= 1) & (n_prior <= 4), "warm (5+)": n_prior >= 5}
    cold_user = {}
    for seg, mask in segs.items():
        cold_user[seg] = dict(n_sessions=int(mask.sum()), methods={
            name: {m: float(main[name]["per"][m][mask].mean()) if mask.any() else float("nan") for m in ("recall@10", "ndcg@10")}
            for name in main})
    # item cold start: restrict relevant items to new (<=3d) vs established jobs
    posted = store.j_posted
    cold_item = {}
    for seg, pred in {"new jobs (<=3 days old)": lambda a: a <= 3, "established jobs (>3 days)": lambda a: a > 3}.items():
        sub_truth = [{j: g for j, g in t.items() if pred(s.day - posted[j])} for s, t in zip(te_s, te_truth)]
        keep = [i for i, t in enumerate(sub_truth) if t]
        tr_sub = [sub_truth[i] for i in keep]
        cold_item[seg] = dict(n_sessions=len(keep), n_positives=int(sum(len(t) for t in tr_sub)), methods={
            name: {k: v for k, v in summarize(evaluate_rankings([r[i] for i in keep], tr_sub)).items() if k in ("recall@10", "ndcg@10")}
            for name, r in rankings.items()})
    new_share = float(np.mean([sum(1 for j in t if s.day - posted[j] <= 3) / len(t) for s, t in zip(te_s, te_truth)]))

    imp = model.booster_.feature_importance("gain")
    importance = sorted(zip(FEATURE_COLUMNS, (imp / imp.sum()).tolist()), key=lambda x: -x[1])

    results = dict(
        config=asdict(cfg),
        dataset=dict(**{k: ds.meta[k] for k in ("n_users", "n_jobs", "n_interactions", "n_days", "train_end", "val_end", "click_rate", "apply_rate")},
                     active_jobs_test_start=int(retriever.active_mask(ds.split_days("test")[0]).sum())),
        sessions=dict(train=len(tr_s), val=len(va_s), test=len(te_s), train_rows=len(f_tr), test_rows=len(f_te)),
        training=dict(best_iteration=best_it, val_candidate=val_candidate),
        main={k: _public(v) for k, v in main.items()}, best_baseline=best_base, significance=significance,
        retrieval=retrieval, ablation=ablation, cold_user=cold_user, cold_item=cold_item, new_job_positive_share=new_share,
        feature_importance=importance, runtime_sec=round(time.time() - t0, 1),
    )
    write_report(results, cfg.reports_dir)
    log(f"done in {time.time() - t0:.0f}s -> {cfg.reports_dir}/RESULTS.md")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifacts-dir", default="artifacts")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--embedder", choices=["sbert", "lsa"], default="sbert")
    ap.add_argument("--small", action="store_true", help="tiny dataset for CI smoke tests")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    cfg = Config(a.data_dir, a.artifacts_dir, a.reports_dir, a.embedder, seed=a.seed, ablation=not a.no_ablation)
    if a.small:
        cfg.n_users, cfg.n_jobs, cfg.n_interactions, cfg.train_sessions = 300, 800, 25_000, 1500
    run(cfg)


if __name__ == "__main__":
    main()
