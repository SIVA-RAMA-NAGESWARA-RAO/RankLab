"""LightGBM LambdaRank reranker: training, scoring, per-session ranking and per-prediction explanations."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS

DEFAULT_PARAMS = dict(
    objective="lambdarank",
    learning_rate=0.05,
    n_estimators=600,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    label_gain=[0, 1, 3],  # gain = 2^grade - 1 for grades 0 / 1 (click) / 2 (apply)
    n_jobs=4,
    verbose=-1,
)


def _groups(frame: pd.DataFrame) -> np.ndarray:
    return frame.groupby("session_id", sort=False).size().to_numpy()


def train_ranker(train: pd.DataFrame, val: pd.DataFrame, features: list[str] | None = None, seed: int = 7,
                 params: dict | None = None, early_stopping: int = 40) -> lgb.LGBMRanker:
    """Fit LambdaRank on session-grouped rows; early-stop on validation nDCG@10 (val is time-after train)."""
    features = features or FEATURE_COLUMNS
    p = {**DEFAULT_PARAMS, **(params or {}), "random_state": seed}
    model = lgb.LGBMRanker(**p)
    warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
    model.fit(
        train[features], train["label"], group=_groups(train),
        eval_set=[(val[features], val["label"])], eval_group=[_groups(val)], eval_at=[10],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
    )
    return model


def score(model: lgb.LGBMRanker, frame: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    return model.predict(frame[features or FEATURE_COLUMNS])


def rank_sessions(frame: pd.DataFrame, scores: np.ndarray, depth: int = 100) -> list[np.ndarray]:
    """Per session (in session_id order): candidate job indices sorted by descending score."""
    sid = frame["session_id"].to_numpy()
    jobs = frame["job_idx"].to_numpy()
    bounds = np.flatnonzero(np.diff(sid)) + 1
    out = []
    for js, ss in zip(np.split(jobs, bounds), np.split(scores, bounds)):
        out.append(js[np.argsort(-ss, kind="stable")][:depth])
    return out


def explain(model: lgb.LGBMRanker, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
    """Top-``top`` features per row by |contribution| using LightGBM's exact TreeSHAP (``pred_contrib``)."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]  # last column is the bias term
    names = list(X.columns)
    out = []
    for i in range(len(X)):
        idx = np.argsort(-np.abs(contrib[i]))[:top]
        val = X.iloc[i]
        out.append([dict(feature=names[j], value=None if pd.isna(val.iloc[j]) else round(float(val.iloc[j]), 4),
                         contribution=round(float(contrib[i, j]), 4)) for j in idx])
    return out
