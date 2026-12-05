from src.career_agent import analyze_job, evaluate_agent, learning_plan, save_profile, save_job, get_profile, run_agent, init_store


def test_skill_extraction_and_transparent_fit(tmp_path, monkeypatch):
    monkeypatch.setenv("RANKLAB_CAREER_DB", str(tmp_path / "career.sqlite3"))
    init_store()
    profile = {"headline": "Python backend developer", "skills": ["python", "fastapi", "postgresql"],
               "experience_summary": "Built REST APIs using FastAPI and SQL."}
    result = analyze_job(profile, "Backend Engineer", "Example", 
                         "We need Python, FastAPI, PostgreSQL, Docker and AWS experience. " * 3)
    assert "python" in result["fit"]["matched_skills"]
    assert "docker" in result["fit"]["missing_or_unverified_skills"]
    assert 0 <= result["fit"]["score"] <= 100
    assert "not a probability" in result["fit"]["score_note"]


def test_profile_persistence_and_agent_tool_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("RANKLAB_CAREER_DB", str(tmp_path / "career.sqlite3"))
    init_store()
    save_profile({"user_id": "test-user-123", "headline": "Backend engineer", "skills": ["Python", "SQL"]})
    assert get_profile("test-user-123")["headline"] == "Backend engineer"
    response = run_agent("test-user-123", "Review my career profile")
    assert response["intent"] == "career_profile_review"
    assert response["tools_used"][0]["tool"] == "get_profile"
    assert response["agent_mode"] == "deterministic_fallback"


def test_learning_plan_and_eval_are_bounded():
    analysis = {"fit": {"missing_or_unverified_skills": ["docker", "aws"], "matched_skills": ["python"]}}
    plan = learning_plan(analysis)
    assert len(plan["weeks"]) == 2
    evaluation = evaluate_agent()
    assert evaluation["cases"] == 4
    assert 0 <= evaluation["pass_rate"] <= 1
    assert evaluation["passed"] == evaluation["cases"]


def test_short_job_description_rejected():
    import pytest
    with pytest.raises(ValueError):
        analyze_job({}, "Engineer", "Company", "Too short")


def test_delete_profile_removes_saved_memory(tmp_path, monkeypatch):
    from src.career_agent import delete_profile
    monkeypatch.setenv("RANKLAB_CAREER_DB", str(tmp_path / "career.sqlite3"))
    init_store()
    save_profile({"user_id": "delete-user-1", "headline": "Engineer"})
    assert delete_profile("delete-user-1") is True
    assert get_profile("delete-user-1") is None
    assert delete_profile("delete-user-1") is False


def test_invalid_user_identifier_is_rejected():
    import pytest
    from src.career_agent import get_profile
    with pytest.raises(ValueError):
        get_profile("../../other-user")

def test_evidence_retrieval_and_requirement_signals():
    profile = {
        "headline": "Python backend developer",
        "skills": ["Python", "FastAPI"],
        "experience_summary": "Built a FastAPI service with tested REST endpoints.",
    }
    description = "Required: Python and FastAPI. Preferred: Docker. This role builds reliable backend services and tests."
    result = analyze_job(profile, "Backend Engineer", "Example", description)
    assert "python" in result["fit"]["required_skills"]
    assert "docker" in result["fit"]["preferred_skills"]
    python_evidence = next(item for item in result["retrieved_evidence"] if item["skill"] == "python")
    assert python_evidence["profile_evidence"]
    assert python_evidence["job_description_evidence"]

def test_optional_llm_tool_call_loop_is_bounded_and_auditable(tmp_path, monkeypatch):
    from src import career_agent
    monkeypatch.setenv("RANKLAB_CAREER_DB", str(tmp_path / "career.sqlite3"))
    monkeypatch.setenv("RANKLAB_LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("RANKLAB_LLM_API_KEY", "test-only")
    monkeypatch.setenv("RANKLAB_LLM_MODEL", "test-model")
    init_store()
    save_profile({"user_id": "tool-test-user", "headline": "Python backend developer", "skills": ["Python", "FastAPI"]})
    save_job("tool-test-user", "Backend Intern", "Example", "Required: Python and FastAPI. Preferred: Docker. Build and test reliable backend services and APIs.")

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload
        def raise_for_status(self):
            return None
        def json(self):
            return self.payload

    class FakeClient:
        def __init__(self, **kwargs):
            self.responses = [
                FakeResponse({"choices": [{"message": {"content": None, "tool_calls": [
                    {"id": "call-profile", "function": {"name": "get_career_profile", "arguments": "{}"}},
                    {"id": "call-analysis", "function": {"name": "analyze_saved_job", "arguments": "{}"}},
                ]}}]}),
                FakeResponse({"choices": [{"message": {"content": "Your Python evidence matches; Docker is a gap.", "tool_calls": []}}]}),
            ]
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def post(self, *args, **kwargs):
            return self.responses.pop(0)

    monkeypatch.setattr(career_agent.httpx, "Client", FakeClient)
    response = run_agent("tool-test-user", "Find my gaps and build a plan")
    assert response["agent_mode"] == "llm_tool_calling"
    assert "get_career_profile" in [tool["tool"] for tool in response["tools_used"]]
    assert "analyze_saved_job" in [tool["tool"] for tool in response["tools_used"]]
    assert "llm_synthesis" in [tool["tool"] for tool in response["tools_used"]]
    assert "Docker" in response["answer"]
