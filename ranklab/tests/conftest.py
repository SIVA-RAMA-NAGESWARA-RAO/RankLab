from types import SimpleNamespace

import pytest

from data.generate import generate
from src.data import load_dataset
from src.embeddings import build_embeddings
from src.features import FeatureStore
from src.system import build_retriever


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """Small deterministic dataset + feature store (LSA embeddings: offline and fast)."""
    d = tmp_path_factory.mktemp("data")
    generate(d, n_users=150, n_jobs=400, n_interactions=8000, seed=3, verbose=False)
    ds = load_dataset(d)
    u_emb, j_emb = build_embeddings(ds.users, ds.jobs, "lsa")
    store = FeatureStore(ds, u_emb, j_emb)
    return SimpleNamespace(dir=d, ds=ds, store=store, retriever=build_retriever(ds, store), u_emb=u_emb, j_emb=j_emb)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run the whole pipeline on a tiny config once; reused by ranker + API tests."""
    from src.pipeline import Config, run

    root = tmp_path_factory.mktemp("e2e")
    cfg = Config(data_dir=str(root / "data"), artifacts_dir=str(root / "art"), reports_dir=str(root / "rep"),
                 embedder="lsa", n_users=200, n_jobs=500, n_interactions=15000, top_k=100, train_sessions=600, ablation=False)
    results = run(cfg)
    return SimpleNamespace(cfg=cfg, results=results, root=root)
