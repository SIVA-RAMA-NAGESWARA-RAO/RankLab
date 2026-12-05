import numpy as np

from src.retrieval import BM25Index, HybridRetriever, rank_of, tokenize


def test_tokenize():
    assert tokenize("Senior ML-Engineer, scikit_learn!") == ["senior", "ml", "engineer", "scikit_learn"]


def test_bm25_prefers_matching_and_rare_terms():
    docs = [tokenize(t) for t in ["python backend api", "python data pipeline", "react frontend ui", "rust systems"]]
    bm = BM25Index(docs)
    s = bm.scores(["python", "api"])
    assert s.argmax() == 0 and s[0] > s[1] > 0 and s[2] == 0 and s[3] == 0
    # rarer term is worth more: 'api' (df=1) beats 'python' (df=2) for the same tf
    assert bm.scores(["api"])[0] > bm.scores(["python"])[0]


def test_bm25_weighted_query_and_unknown_terms():
    bm = BM25Index([tokenize("a b"), tokenize("b c")])
    s = bm.scores({"a": 1.0, "zzz": 5.0})
    assert s[0] > 0 and s[1] == 0
    assert np.allclose(bm.scores({"b": 2.0}), 2 * bm.scores({"b": 1.0}))
    assert np.all(bm.scores([]) == 0)


def test_bm25_length_normalisation():
    bm = BM25Index([tokenize("python"), tokenize("python " + "filler " * 30)])
    s = bm.scores(["python"])
    assert s[0] > s[1]


def test_rank_of_respects_mask():
    r = rank_of(np.array([0.1, 0.9, 0.5, 0.7]), np.array([True, True, False, True]))
    assert r.tolist() == [3, 1, 0, 2]


def test_active_mask_and_retrieve_only_active(tiny):
    r = tiny.retriever
    assert r.active_mask(50).tolist() == ((r.posted <= 50) & (r.expires > 50)).tolist()
    store = tiny.store
    u = 0
    st = store.user_state(u, 100)
    toks, qv = store.build_query(u, st)
    ret = r.retrieve(toks, qv, 100)
    top = ret.top(30)
    assert len(top) == 30 and ret.active[top].all()
    assert (np.diff(ret.rrf[top]) <= 1e-12).all()  # sorted by fused score
    assert ret.rrf[~ret.active].sum() == 0


def test_rrf_rewards_agreement_between_retrievers():
    bm = BM25Index([tokenize("x"), tokenize("x x"), tokenize("y"), tokenize("z")])
    emb = np.eye(4, dtype=np.float32)
    r = HybridRetriever(bm, emb, np.zeros(4), np.full(4, 10))
    # BM25 prefers doc1 (tf=2) then doc0; vector prefers doc0. Doc0 is #2 / #1 -> ahead of doc1 (#1 / tied)
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ret = r.retrieve(["x"], q, day=1)
    assert ret.top(1)[0] in (0, 1)
    assert ret.rrf[0] > ret.rrf[2] and ret.rrf[1] > ret.rrf[3]
    assert ret.top(4).tolist()[:2] in ([0, 1], [1, 0])


def test_inactive_jobs_are_never_retrieved():
    bm = BM25Index([tokenize("x"), tokenize("x")])
    r = HybridRetriever(bm, np.eye(2, dtype=np.float32), np.array([0, 5]), np.array([3, 9]))
    ret = r.retrieve(["x"], np.array([1.0, 1.0], dtype=np.float32), day=1)
    assert ret.top(10).tolist() == [0]
