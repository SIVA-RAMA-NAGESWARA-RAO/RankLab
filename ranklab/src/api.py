"""FastAPI service.

    uvicorn src.api:app --port 8000
    GET /recommend?user_id=u0042&k=10  ->  ranked jobs, scores and top-3 per-job feature contributions

Env: RANKLAB_DATA_DIR (default ``data``), RANKLAB_ARTIFACTS_DIR (default ``artifacts``).
Contributions are LightGBM ``pred_contrib`` (exact TreeSHAP) values in raw-score space: positive pushes the job up.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from .system import META_FILE, MODEL_FILE, RankLab


class FeatureContribution(BaseModel):
    feature: str
    value: float | None
    contribution: float


class RecommendedJob(BaseModel):
    rank: int
    job_id: str
    title: str
    city: str
    score: float
    top_features: list[FeatureContribution]


class RecommendResponse(BaseModel):
    user_id: str
    as_of_day: int
    cold_start: bool
    n_candidates: int
    items: list[RecommendedJob]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.system = None
    data_dir = os.getenv("RANKLAB_DATA_DIR", "data")
    art_dir = os.getenv("RANKLAB_ARTIFACTS_DIR", "artifacts")
    if (Path(art_dir) / MODEL_FILE).exists() and (Path(art_dir) / META_FILE).exists():
        app.state.system = RankLab.from_artifacts(data_dir, art_dir)
    yield


app = FastAPI(title="RankLab", version="1.0.0", lifespan=lifespan)
app.state.system = None


@app.get("/health")
def health(request: Request) -> dict:
    sys_ = getattr(request.app.state, "system", None)
    return {"status": "ok" if sys_ is not None else "no_model", "model_loaded": sys_ is not None}


@app.get("/recommend", response_model=RecommendResponse)
def recommend(
    request: Request,
    user_id: str = Query(..., description="e.g. u0042"),
    k: int = Query(10, ge=1, le=100),
    as_of_day: int | None = Query(None, ge=0, description="Simulate a past day; default = now (end of logged data)"),
) -> dict:
    sys_: RankLab | None = getattr(request.app.state, "system", None)
    if sys_ is None:
        raise HTTPException(503, "model not loaded - run `python -m src.pipeline` first")
    try:
        return sys_.recommend(user_id, k=k, as_of_day=as_of_day)
    except KeyError:
        raise HTTPException(404, f"unknown user_id: {user_id}")
