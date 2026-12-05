"""Dataset loading and the (time-based) split definition."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LABELS = {"skip": 0, "click": 1, "apply": 2}


@dataclass
class Dataset:
    users: pd.DataFrame
    jobs: pd.DataFrame
    inter: pd.DataFrame
    meta: dict

    @property
    def n_days(self) -> int:
        return int(self.meta["n_days"])

    def split_days(self, split: str) -> tuple[int, int]:
        """Half-open day range [lo, hi) for 'train' | 'val' | 'test'."""
        te, ve, n = int(self.meta["train_end"]), int(self.meta["val_end"]), self.n_days
        return {"train": (0, te), "val": (te, ve), "test": (ve, n)}[split]


def load_dataset(data_dir: str | Path = "data") -> Dataset:
    d = Path(data_dir)
    users = pd.read_json(d / "users.jsonl", lines=True, dtype={"user_id": str})
    jobs = pd.read_json(d / "jobs.jsonl", lines=True, dtype={"job_id": str})
    inter = pd.read_json(d / "interactions.jsonl", lines=True, dtype={"user_id": str, "job_id": str})
    inter["label"] = inter["action"].map(LABELS).astype(int)
    meta = json.loads((d / "meta.json").read_text())
    return Dataset(users=users, jobs=jobs, inter=inter, meta=meta)
