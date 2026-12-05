import numpy as np
import pandas as pd

from src.features import (FEATURE_COLUMNS, FeatureStore, build_ranking_frame, jaccard, location_match, recency_decay,
                          seniority_features)


def test_jaccard_and_overlap():
    user = np.array([1, 1, 1, 0, 0], dtype=bool)
    jobs = np.array([[1, 1, 0, 0, 0], [0, 0, 0, 1, 1], [1, 1, 1, 0, 0]], dtype=bool)
    jac, ov = jaccard(user, jobs)
    assert np.allclose(jac, [2 / 3, 0.0, 1.0])
    assert ov.tolist() == [2, 0, 3]


def test_jaccard_empty_sets_are_safe():
    jac, _ = jaccard(np.zeros(4, dtype=bool), np.zeros((2, 4), dtype=bool))
    assert np.all(jac == 0)


def test_location_match_levels():
    city = np.array([3, 3, 5, 5])
    remote = np.array([False, True, True, False])
    loc, same = location_match(3, True, city, remote)
    assert loc.tolist() == [1.0, 0.5, 0.5, -1.0]
    assert same.tolist() == [1.0, 1.0, 0.0, 0.0]
    loc2, _ = location_match(3, False, city, remote)
    assert loc2.tolist() == [1.0, 0.0, 0.0, -1.0]


def test_seniority_and_recency():
    diff, ad = seniority_features(2, np.array([0, 2, 4]))
    assert diff.tolist() == [-2, 0, 2] and ad.tolist() == [2, 0, 2]
    r = recency_decay(np.array([0, 14, 28, -5]))
    assert r[0] == 1.0 and r[0] > r[1] > r[2] and np.isclose(r[1], np.exp(-1)) and r[3] == 1.0


def test_user_state_only_uses_strictly_earlier_days(tiny):
    store = tiny.store
    u = int(np.bincount(store.i_user).argmax())
    for day in (0, 10, 60, 119):
        st = store.user_state(u, day)
        m = (store.i_user == u) & (store.i_day < day)
        assert st.n_impr == m.sum()
        assert st.n_pos == (store.i_label[m] > 0).sum()


def test_features_do_not_change_when_the_future_is_removed(tiny):
    """Leakage test: drop every interaction on/after day D; features for a day-D session must be identical."""
    ds, store = tiny.ds, tiny.store
    sessions = store.make_sessions("test", max_sessions=15, seed=1)
    s = sessions[len(sessions) // 2]
    D = s.day
    from src.data import Dataset

    past = ds.inter[ds.inter.day < D].reset_index(drop=True)
    store_past = FeatureStore(Dataset(ds.users, ds.jobs, past, ds.meta), tiny.u_emb, tiny.j_emb)
    a = build_ranking_frame(store, tiny.retriever, [s], top_k=50)
    b = build_ranking_frame(store_past, tiny.retriever, [s], top_k=50)
    pd.testing.assert_frame_equal(a[FEATURE_COLUMNS], b[FEATURE_COLUMNS])
    assert (a.job_idx.to_numpy() == b.job_idx.to_numpy()).all()


def test_ranking_frame_shape_labels_and_cold_history(tiny):
    store = tiny.store
    sessions = store.make_sessions("train", max_sessions=20, seed=0)
    fr = build_ranking_frame(store, tiny.retriever, sessions, top_k=40)
    assert list(fr[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert fr.groupby("session_id").size().max() <= 40
    assert fr.session_id.is_monotonic_increasing
    assert set(fr.label.unique()) <= {0, 1, 2}
    # candidates are all active on the session day
    day = fr.day.to_numpy()
    assert ((store.j_posted[fr.job_idx] <= day) & (store.j_expires[fr.job_idx] > day)).all()
    # non-history features are never NaN
    non_hist = [c for c in FEATURE_COLUMNS if not c.startswith("hist_")]
    assert not fr[non_hist].isna().any().any()
    # users with no prior positives have NaN affinity features (missing, not zero)
    cold = fr[fr.hist_n_pos == 0]
    if len(cold):
        assert cold.hist_cat_affinity.isna().all()


def test_make_sessions_filters_and_truth(tiny):
    store = tiny.store
    ss = store.make_sessions("test")
    assert ss and all(s.labels.max() > 0 for s in ss)
    lo, hi = store.ds.split_days("test")
    assert all(lo <= s.day < hi for s in ss)
    s = ss[0]
    assert all(g in (1, 2) for g in s.truth().values())
