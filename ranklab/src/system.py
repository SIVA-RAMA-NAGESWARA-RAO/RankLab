"""Glue: dataset + embeddings + feature store + hybrid retriever (+ trained ranker) = recommender."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import Dataset, load_dataset
from .embeddings import build_embeddings
from .features import FEATURE_COLUMNS, FeatureStore
from .ranker import explain
from .retrieval import BM25Index, HybridRetriever, tokenize

MODEL_FILE = "ranker.joblib"
META_FILE = "model_meta.json"


def build_retriever(ds: Dataset, store: FeatureStore) -> HybridRetriever:
    docs = [tokenize(f"{r.title} {r.description}") for r in ds.jobs.itertuples()]
    return HybridRetriever(BM25Index(docs), store.job_emb, store.j_posted, store.j_expires)


class RankLab:
    def __init__(self, ds: Dataset, store: FeatureStore, retriever: HybridRetriever, model=None, top_k_retrieve: int = 100):
        self.ds, self.store, self.retriever, self.model = ds, store, retriever, model
        self.top_k_retrieve = top_k_retrieve

    @classmethod
    def build(cls, data_dir: str | Path, artifacts_dir: str | Path, embedder: str = "sbert", load_model: bool = True):
        ds = load_dataset(data_dir)
        u_emb, j_emb = build_embeddings(ds.users, ds.jobs, embedder, cache_dir=artifacts_dir)
        store = FeatureStore(ds, u_emb, j_emb)
        model = None
        mp = Path(artifacts_dir) / MODEL_FILE
        if load_model and mp.exists():
            model = joblib.load(mp)
        return cls(ds, store, build_retriever(ds, store), model)

    @classmethod
    def from_artifacts(cls, data_dir: str | Path, artifacts_dir: str | Path):
        """Serving entrypoint: use the embedder recorded at training time."""
        meta = json.loads((Path(artifacts_dir) / META_FILE).read_text())
        system = cls.build(data_dir, artifacts_dir, embedder=meta["embedder"])
        system.top_k_retrieve = int(meta.get("top_k", 100))  # same candidate depth as training/eval
        return system

    def recommend(self, user_id: str, k: int = 10, as_of_day: int | None = None, explain_top: int = 3) -> dict:
        """Retrieve -> rerank -> explain. ``as_of_day`` defaults to "now" (the day after the last logged day)."""
        if self.model is None:
            raise RuntimeError("no trained ranker loaded; run `python -m src.pipeline` first")
        if user_id not in self.store.u_index:
            raise KeyError(user_id)
        u = self.store.u_index[user_id]
        day = self.ds.n_days if as_of_day is None else int(as_of_day)
        st = self.store.user_state(u, day)
        toks, qv = self.store.build_query(u, st)
        ret = self.retriever.retrieve(toks, qv, day)
        cand = ret.top(self.top_k_retrieve)
        already_applied = st.pos_jobs[st.pos_w == 2]
        cand = cand[~np.isin(cand, already_applied)]  # don't re-recommend jobs the user already applied to
        if len(cand) == 0:
            return dict(user_id=user_id, as_of_day=day, cold_start=st.n_pos == 0, n_candidates=0, items=[])
        X = pd.DataFrame(self.store.features(st, cand, ret), columns=FEATURE_COLUMNS)
        scores = self.model.predict(X)
        order = np.argsort(-scores, kind="stable")[:k]
        top_X = X.iloc[order]
        why = explain(self.model, top_X, top=explain_top)
        jobs = self.ds.jobs
        items = []
        for rank, (i, w) in enumerate(zip(order, why), start=1):
            row = jobs.iloc[cand[i]]
            items.append(dict(rank=rank, job_id=row.job_id, title=row.title, city=row.city, score=round(float(scores[i]), 4),
                              top_features=w))
        return dict(user_id=user_id, as_of_day=day, cold_start=st.n_pos == 0, n_candidates=int(len(cand)), items=items)
