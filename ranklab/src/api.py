"""RankLab recommendation API and career-intelligence service."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from . import career_agent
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


class CareerProfileInput(BaseModel):
    user_id: str = Field(min_length=8, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(default="", max_length=100)
    headline: str = Field(default="", max_length=240)
    skills: list[str] = Field(default_factory=list, max_length=100)
    experience_summary: str = Field(default="", max_length=8000)
    target_roles: list[str] = Field(default_factory=list, max_length=20)
    location: str = Field(default="", max_length=120)


class CareerJobInput(BaseModel):
    user_id: str = Field(min_length=8, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    title: str = Field(min_length=1, max_length=160)
    company: str = Field(default="", max_length=160)
    description: str = Field(min_length=80, max_length=20000)


class CareerAgentInput(BaseModel):
    user_id: str = Field(min_length=8, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    job_id: str | None = Field(default=None, max_length=80)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.system = None
    app.state.career_tools_ready = False
    try:
        career_agent.init_store()
        app.state.career_tools_ready = True
    except Exception as exc:
        app.state.career_storage_error = type(exc).__name__
    data_dir = os.getenv("RANKLAB_DATA_DIR", "data")
    art_dir = os.getenv("RANKLAB_ARTIFACTS_DIR", "artifacts")
    if (Path(art_dir) / MODEL_FILE).exists() and (Path(art_dir) / META_FILE).exists():
        try:
            app.state.system = RankLab.from_artifacts(data_dir, art_dir)
        except Exception as exc:
            # Keep health and career tools available even if the recommender artifact is invalid.
            app.state.model_load_error = type(exc).__name__
    yield


app = FastAPI(
    title="RankLab",
    description="Explainable job ranking plus persistent, evidence-based career intelligence.",
    version="2.0.0",
    lifespan=lifespan,
)
app.state.system = None


@app.get("/health")
def health(request: Request) -> dict:
    sys_ = getattr(request.app.state, "system", None)
    return {
        "status": "ok" if sys_ is not None else "degraded",
        "model_loaded": sys_ is not None,
        "career_tools_ready": getattr(request.app.state, "career_tools_ready", False),
        "career_storage_error": getattr(request.app.state, "career_storage_error", None),
        "model_load_error": getattr(request.app.state, "model_load_error", None),
    }


@app.get("/career/health")
def career_health(request: Request) -> dict:
    if not getattr(request.app.state, "career_tools_ready", False):
        raise HTTPException(503, "Career memory storage is not available.")
    return {"status": "ok", "storage": career_agent.storage_backend(), "agent_mode": "deterministic_tool_orchestration"}


@app.get("/recommend", response_model=RecommendResponse)
def recommend(
    request: Request,
    user_id: str = Query(..., description="Sample user identifier, e.g. u0042"),
    k: int = Query(10, ge=1, le=100),
    as_of_day: int | None = Query(None, ge=0, description="Simulate a past day; default = now"),
) -> dict:
    sys_: RankLab | None = getattr(request.app.state, "system", None)
    if sys_ is None:
        raise HTTPException(503, "Recommendation model is not loaded. Career profile and job-analysis tools remain available.")
    try:
        return sys_.recommend(user_id, k=k, as_of_day=as_of_day)
    except KeyError:
        raise HTTPException(404, f"Unknown sample user_id: {user_id}")
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc))


@app.put("/career/profile")
def put_career_profile(payload: CareerProfileInput) -> dict[str, Any]:
    try:
        return career_agent.save_profile(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/career/profile/{user_id}")
def read_career_profile(user_id: str) -> dict[str, Any]:
    try:
        profile = career_agent.get_profile(user_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if profile is None:
        raise HTTPException(404, "Career profile not found.")
    return profile


@app.delete("/career/profile/{user_id}")
def remove_career_profile(user_id: str) -> dict[str, bool]:
    try:
        deleted = career_agent.delete_profile(user_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if not deleted:
        raise HTTPException(404, "Career profile not found.")
    return {"deleted": True}


@app.post("/career/jobs")
def create_career_job(payload: CareerJobInput) -> dict[str, Any]:
    try:
        return career_agent.save_job(payload.user_id, payload.title, payload.company, payload.description)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/career/jobs/{job_id}")
def read_career_job(job_id: str, user_id: str = Query(..., min_length=8, max_length=80)) -> dict[str, Any]:
    try:
        job = career_agent.get_job(user_id, job_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if job is None:
        raise HTTPException(404, "Saved job description not found.")
    return job


@app.post("/career/agent")
def career_agent_turn(payload: CareerAgentInput) -> dict[str, Any]:
    try:
        return career_agent.run_agent(payload.user_id, payload.message, payload.job_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/career/evaluate")
def career_agent_evaluation() -> dict[str, Any]:
    return career_agent.evaluate_agent()
