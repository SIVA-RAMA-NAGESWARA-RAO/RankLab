import numpy as np

from data.generate import generate
from src.data import load_dataset


def test_schema_and_sizes(tiny):
    ds = tiny.ds
    assert len(ds.users) == 150 and len(ds.jobs) == 400 and len(ds.inter) == 8000
    assert {"user_id", "headline", "skills", "city", "open_to_remote", "seniority", "signup_day"} <= set(ds.users.columns)
    assert {"job_id", "skills", "city", "remote", "seniority", "posted_day", "expires_day", "category"} <= set(ds.jobs.columns)
    assert set(ds.inter.action) <= {"skip", "click", "apply"}
    # hidden generator state must not leak into the exported files
    assert not {"quality", "pref_size", "secondary"} & (set(ds.users.columns) | set(ds.jobs.columns))


def test_time_split_is_disjoint_and_ordered(tiny):
    ds = tiny.ds
    tr, va, te = ds.split_days("train"), ds.split_days("val"), ds.split_days("test")
    assert tr[0] == 0 and tr[1] == va[0] and va[1] == te[0] and te[1] == ds.n_days
    d = ds.inter.day
    assert (d.between(0, ds.n_days - 1)).all()
    assert ds.inter.ts.is_monotonic_increasing  # ISO strings sort chronologically
    assert d.is_monotonic_increasing


def test_events_respect_signup_and_job_lifetime(tiny):
    ds = tiny.ds
    m = ds.inter.merge(ds.users[["user_id", "signup_day"]], on="user_id").merge(ds.jobs[["job_id", "posted_day", "expires_day"]], on="job_id")
    assert (m.day >= m.signup_day).all()
    assert ((m.day >= m.posted_day) & (m.day < m.expires_day)).all()


def test_generation_is_deterministic(tmp_path):
    generate(tmp_path / "a", 50, 100, 1000, seed=11, verbose=False)
    generate(tmp_path / "b", 50, 100, 1000, seed=11, verbose=False)
    for f in ("users.jsonl", "jobs.jsonl", "interactions.jsonl"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    a = load_dataset(tmp_path / "a")
    assert np.isclose(a.meta["click_rate"], (a.inter.label > 0).mean())
