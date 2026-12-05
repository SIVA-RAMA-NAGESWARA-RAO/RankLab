"""Non-learned baselines. Both rank the *entire* active catalogue (no retrieval cut-off), which is the
most favourable setting for them."""
from __future__ import annotations

import numpy as np

from .features import FeatureStore, Session
from .retrieval import HybridRetriever


def popularity_rankings(store: FeatureStore, retriever: HybridRetriever, sessions: list[Session], depth: int = 100):
    """Baseline A: trending jobs - weighted positives in the last 14 days (ties: all-time), active jobs only."""
    out = []
    for s in sessions:
        idx = np.flatnonzero(retriever.active_mask(s.day))
        p14, pall = store.popularity(s.day)
        order = np.lexsort((-pall[idx], -p14[idx]))[:depth]
        out.append(idx[order])
    return out


def embedding_rankings(store: FeatureStore, retriever: HybridRetriever, sessions: list[Session], depth: int = 100):
    """Baseline B: cosine(user-profile embedding, job embedding) over active jobs. No history, no other signals."""
    out = []
    for s in sessions:
        idx = np.flatnonzero(retriever.active_mask(s.day))
        sims = store.job_emb[idx] @ store.user_emb[s.user]
        out.append(idx[np.argsort(-sims, kind="stable")[:depth]])
    return out
