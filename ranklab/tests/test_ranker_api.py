import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api
from src.features import FEATURE_COLUMNS
from src.system import RankLab


def test_pipeline_writes_artifacts_and_report(trained):
    root = trained.root
    assert (root / "art" / "ranker.joblib").exists()
    md = (root / "rep" / "RESULTS.md").read_text()
    assert "Baselines vs candidate" in md and "Cold-start analysis" in md
    res = json.loads((root / "rep" / "results.json").read_text())
    for name in res["main"]:
        for m in ("recall@10", "mrr", "ndcg@10", "map"):
            assert 0.0 <= res["main"][name]["mean"][m] <= 1.0


def test_candidate_beats_popularity_on_tiny_run(trained):
    main = trained.results["main"]
    names = list(main)
    assert main[names[-1]]["mean"]["ndcg@10"] > main[names[0]]["mean"]["ndcg@10"]


@pytest.fixture(scope="module")
def client(trained):
    system = RankLab.from_artifacts(trained.cfg.data_dir, trained.cfg.artifacts_dir)
    api.app.state.system = system
    yield TestClient(api.app), system
    api.app.state.system = None


def test_recommend_returns_ranked_jobs_with_top3_contributions(client):
    c, system = client
    uid = system.ds.users.user_id.iloc[3]
    r = c.get("/recommend", params={"user_id": uid, "k": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["user_id"] == uid and len(body["items"]) == 7
    scores = [i["score"] for i in body["items"]]
    assert scores == sorted(scores, reverse=True)
    assert [i["rank"] for i in body["items"]] == list(range(1, 8))
    assert len({i["job_id"] for i in body["items"]}) == 7
    for it in body["items"]:
        assert len(it["top_features"]) == 3
        mags = [abs(f["contribution"]) for f in it["top_features"]]
        assert mags == sorted(mags, reverse=True)
        assert all(f["feature"] in FEATURE_COLUMNS for f in it["top_features"])


def test_contributions_sum_to_score(client):
    """TreeSHAP additivity: sum of all contributions + bias == raw model score."""
    _, system = client
    import pandas as pd

    st = system.store.user_state(0, system.ds.n_days)
    toks, qv = system.store.build_query(0, st)
    ret = system.retriever.retrieve(toks, qv, system.ds.n_days)
    cand = ret.top(20)
    X = pd.DataFrame(system.store.features(st, cand, ret), columns=FEATURE_COLUMNS)
    contrib = system.model.predict(X, pred_contrib=True)
    assert np.allclose(contrib.sum(axis=1), system.model.predict(X), atol=1e-5)


def test_cold_start_user_still_gets_recommendations(client):
    c, system = client
    users = system.ds.users
    uid = users.user_id.iloc[0]
    r = c.get("/recommend", params={"user_id": uid, "k": 5, "as_of_day": int(users.signup_day.iloc[0])})
    assert r.status_code == 200
    body = r.json()
    assert body["cold_start"] is True and len(body["items"]) == 5


def test_api_errors(client):
    c, _ = client
    assert c.get("/recommend", params={"user_id": "nope"}).status_code == 404
    assert c.get("/recommend", params={"user_id": "u0001", "k": 0}).status_code == 422
    assert c.get("/recommend").status_code == 422
    assert c.get("/health").json()["model_loaded"] is True


def test_api_without_model_returns_503():
    api.app.state.system = None
    assert TestClient(api.app).get("/recommend", params={"user_id": "u0001"}).status_code == 503
