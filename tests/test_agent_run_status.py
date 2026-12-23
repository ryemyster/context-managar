import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import config
from app.models import AgentRunResponse
from app.routes.agents import router


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    (tmp_path / "records").mkdir()
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _save(tmp_path, record):
    (tmp_path / "records" / "agents-run-1.json").write_text(json.dumps(record))


def test_status_of_a_running_run_has_every_response_field(client, tmp_path):
    _save(tmp_path, {"status": "running", "response": {}})
    body = client.get("/agents/run/status/agents-run-1").json()
    assert set(body) == set(AgentRunResponse.model_fields)
    assert body["status"] == "running"
    assert body["final_answer"] == ""


def test_status_of_a_finished_run_returns_its_saved_answer(client, tmp_path):
    saved = {
        "task": "t", "final_answer": "a", "tool_calls_made": [{"name": "grep"}], "iterations": 3,
        "stopped_reason": "final_answer", "warnings": ["w"], "memory_context_used": True,
        "memory_hits": 2, "plan_state": {"goal": "g"}, "verification": {"passed": True},
        "evidence_coverage": {"complete": True},
    }
    _save(tmp_path, {"status": "verified", "response": saved})
    body = client.get("/agents/run/status/agents-run-1").json()
    assert {key: body[key] for key in saved} == saved
    assert body["status"] == "verified"
