"""First-stage retrieval: BM25 (sparse) + dense vector search, fused with Reciprocal Rank Fusion.

BM25 is implemented directly on a scipy CSR matrix (BM25 weights are precomputed per document/term,
a query is a sparse weight vector, scoring is one sparse mat-vec) - no per-document Python loops.
Dense retrieval is exact brute-force cosine; at real scale this would be an ANN index (FAISS/HNSW).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
from scipy.sparse import csr_matrix

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        n = len(docs)
        tfs = [Counter(d) for d in docs]
        df: Counter = Counter()
        for tf in tfs:
            df.update(tf.keys())
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
        doc_len = np.array([len(d) for d in docs], dtype=float)
        avgdl = doc_len.mean() if n and doc_len.mean() > 0 else 1.0
        rows, cols, vals = [], [], []
        for r, tf in enumerate(tfs):
            norm = k1 * (1.0 - b + b * doc_len[r] / avgdl)
            for t, c in tf.items():
                i = self.vocab[t]
                rows.append(r)
                cols.append(i)
                vals.append(self.idf[i] * c * (k1 + 1.0) / (c + norm))
        self.matrix = csr_matrix((vals, (rows, cols)), shape=(n, len(self.vocab)))

    def scores(self, query: Iterable[str] | Mapping[str, float]) -> np.ndarray:
        """BM25 score for every document. ``query`` is a token list or a {token: weight} mapping."""
        items = query.items() if isinstance(query, Mapping) else Counter(query).items()
        q = np.zeros(len(self.vocab))
        for t, w in items:
            i = self.vocab.get(t)
            if i is not None:
                q[i] += w
        return np.asarray(self.matrix @ q).ravel()


def rank_of(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """1-based rank of each element among ``mask``-ed elements (0 where masked out)."""
    idx = np.flatnonzero(mask)
    order = np.argsort(-scores[idx], kind="stable")
    ranks = np.zeros(len(scores), dtype=np.int32)
    ranks[idx[order]] = np.arange(1, len(idx) + 1)
    return ranks


@dataclass
class Retrieval:
    """Scores for *all* jobs for one query at one point in time."""
    bm25: np.ndarray
    vec: np.ndarray
    rrf: np.ndarray
    active: np.ndarray

    def top(self, k: int) -> np.ndarray:
        """Indices of the top-k active jobs by fused score."""
        idx = np.flatnonzero(self.active)
        k = min(k, len(idx))
        if k == 0:
            return idx
        part = idx[np.argpartition(-self.rrf[idx], k - 1)[:k]]
        return part[np.argsort(-self.rrf[part], kind="stable")]


class HybridRetriever:
    def __init__(self, bm25: BM25Index, job_emb: np.ndarray, posted: np.ndarray, expires: np.ndarray, rrf_k: int = 60):
        self.bm25, self.job_emb = bm25, job_emb
        self.posted, self.expires, self.rrf_k = np.asarray(posted), np.asarray(expires), rrf_k

    def active_mask(self, day: int) -> np.ndarray:
        """Jobs that are open on ``day`` (posted on/before it, not yet expired)."""
        return (self.posted <= day) & (self.expires > day)

    def retrieve(self, query_tokens: Iterable[str] | Mapping[str, float], query_vec: np.ndarray, day: int) -> Retrieval:
        active = self.active_mask(day)
        s_b = self.bm25.scores(query_tokens)
        s_v = self.job_emb @ query_vec
        r_b = rank_of(s_b, active & (s_b > 0))  # docs with no term match get no BM25 vote
        r_v = rank_of(s_v, active)
        rrf = np.where(r_b > 0, 1.0 / (self.rrf_k + r_b), 0.0) + np.where(r_v > 0, 1.0 / (self.rrf_k + r_v), 0.0)
        return Retrieval(bm25=s_b, vec=s_v, rrf=rrf, active=active)
