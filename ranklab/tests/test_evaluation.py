import math

import numpy as np

from src.evaluate import (average_precision, bootstrap_ci, evaluate_rankings, ndcg_at_k, paired_bootstrap_delta,
                          recall_at_k, reciprocal_rank, summarize)


def test_recall_at_k():
    assert recall_at_k([1, 2, 3, 4], {2: 1, 9: 1}, k=2) == 0.5  # 9 is never retrieved -> still in the denominator
    assert recall_at_k([1, 2, 3], {}, k=3) == 0.0
    assert recall_at_k([5, 6], {5: 1}, k=1) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank([7, 8, 9], {9: 1}) == 1 / 3
    assert reciprocal_rank([7, 8, 9], {1: 1}) == 0.0
    assert reciprocal_rank([7, 8, 9], {9: 1}, k=2) == 0.0


def test_average_precision_hand_computed():
    # relevant at ranks 1 and 3 of 2 relevant: (1/1 + 2/3) / 2
    assert math.isclose(average_precision(["a", "x", "b"], {"a": 1, "b": 1}), (1 + 2 / 3) / 2)
    # an unretrieved relevant item lowers AP
    assert math.isclose(average_precision(["a"], {"a": 1, "zz": 1}), 0.5)


def test_ndcg_perfect_worst_and_graded():
    rel = {"a": 2, "b": 1}
    assert math.isclose(ndcg_at_k(["a", "b", "x"], rel, 10), 1.0)
    assert ndcg_at_k(["x", "y"], rel, 10) == 0.0
    swapped = ndcg_at_k(["b", "a"], rel, 10)
    assert 0 < swapped < 1  # putting the click above the apply is penalised (graded gains)
    expected = (1 / math.log2(2) + 3 / math.log2(3)) / (3 / math.log2(2) + 1 / math.log2(3))
    assert math.isclose(swapped, expected)


def test_ndcg_cutoff():
    assert ndcg_at_k(["x", "a"], {"a": 1}, k=1) == 0.0
    assert math.isclose(ndcg_at_k(["x", "a"], {"a": 1}, k=2), 1 / math.log2(3))


def test_evaluate_rankings_and_summary():
    per = evaluate_rankings([["a", "b"], ["x", "y"]], [{"a": 1}, {"b": 1}], k=10)
    s = summarize(per)
    assert s["recall@10"] == 0.5 and s["mrr"] == 0.5 and math.isclose(s["ndcg@10"], 0.5) and math.isclose(s["map"], 0.5)


def test_bootstrap_ci_brackets_mean_and_is_seeded():
    v = np.random.default_rng(0).random(500)
    lo, hi = bootstrap_ci(v, seed=1)
    assert lo < v.mean() < hi and (lo, hi) == bootstrap_ci(v, seed=1)


def test_paired_bootstrap_detects_difference_and_null():
    a = np.random.default_rng(1).random(400)
    same = paired_bootstrap_delta(a, a.copy())
    assert same["delta"] == 0.0 and same["lo"] == 0.0 == same["hi"]
    better = paired_bootstrap_delta(a + 0.2, a)
    assert better["lo"] > 0 and better["p_le_0"] == 0.0
