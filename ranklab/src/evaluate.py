"""Offline ranking metrics + bootstrap confidence intervals.

Conventions
-----------
* ``ranked``: sequence of unique item ids, best first (evaluated up to ``depth`` for MRR / MAP).
* ``rel``: ``{item_id: grade}`` of the user's true positives in the evaluation window
  (grade 1 = click, 2 = apply). Binary metrics treat any grade > 0 as relevant; nDCG uses gain 2^grade - 1.
* Every relevant item counts in the denominator, even if the system never retrieved it - so retrieval
  misses are penalised rather than hidden.
* A *session* = one (user, day) with at least one positive; metrics are averaged over sessions.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

METRICS = ("recall@10", "mrr", "ndcg@10", "map")


def recall_at_k(ranked: Sequence, rel: Mapping, k: int = 10) -> float:
    if not rel:
        return 0.0
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def reciprocal_rank(ranked: Sequence, rel: Mapping, k: int | None = None) -> float:
    for i, item in enumerate(ranked[:k]):
        if item in rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence, rel: Mapping, k: int = 10) -> float:
    if not rel:
        return 0.0
    dcg = sum((2 ** rel[it] - 1) / math.log2(i + 2) for i, it in enumerate(ranked[:k]) if it in rel)
    ideal = sorted((2 ** g - 1 for g in rel.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranked: Sequence, rel: Mapping, k: int | None = None) -> float:
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for i, item in enumerate(ranked[:k]):
        if item in rel:
            hits += 1
            total += hits / (i + 1)
    return total / len(rel)


def evaluate_rankings(
    rankings: Sequence[Sequence], truths: Sequence[Mapping], k: int = 10, depth: int = 100
) -> dict[str, np.ndarray]:
    """Per-session metric arrays."""
    assert len(rankings) == len(truths)
    out = {m: np.zeros(len(truths)) for m in METRICS}
    for i, (r, t) in enumerate(zip(rankings, truths)):
        out["recall@10"][i] = recall_at_k(r, t, k)
        out["mrr"][i] = reciprocal_rank(r, t, depth)
        out["ndcg@10"][i] = ndcg_at_k(r, t, k)
        out["map"][i] = average_precision(r, t, depth)
    return out


def summarize(per_session: Mapping[str, np.ndarray]) -> dict[str, float]:
    return {m: float(v.mean()) if len(v) else float("nan") for m, v in per_session.items()}


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over sessions."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    means = values[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean of (a - b) over paired sessions with a 95% bootstrap CI and a one-sided p(delta <= 0)."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return dict(delta=float(d.mean()), lo=float(np.quantile(means, 0.025)), hi=float(np.quantile(means, 0.975)),
                p_le_0=float((means <= 0).mean()))
