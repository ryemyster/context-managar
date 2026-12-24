"""Tests for request_log.py — one saved row per request, from the middleware to the database."""

import json
import os
import sqlite3
import sys
from unittest.mock import AsyncMock, patch

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config, metrics as metrics_module, model_usage, request_log
from app.agent_runner import AgentResult
from app.main import app
from app.metrics_sink import MetricsSink, connect
from app.routes import agents


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """Runs with a real sink; call it to get the rows saved so far."""
    db = tmp_path / "metrics.sqlite3"
    repo = tmp_path / "repos" / "owner" / "repo"
    repo.mkdir(parents=True)
    (repo / "a.py").write_text("x = 1\n" * 100)
    sink = MetricsSink()
    sink.enable(True)
    for name, value in {"METRICS_DB_PATH": db, "REPO_ROOT": tmp_path / "repos", "OUTPUT_DIR": tmp_path / "out"}.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(request_log, "sink", sink)
    monkeypatch.setattr(metrics_module, "sink", sink)

    def rows(table="requests"):
        sink.flush()
        if not db.exists():
            return []
        conn = connect(db, readonly=True)
        try:
            return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY ts")]
        finally:
            conn.close()
    return rows


def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")


async def answer(self, request):
    model_usage.report(model_usage.Usage(tokens_in=700, tokens_out=30, output_ms=1500.0, load_ms=0.0))
    return '{"purpose": "p", "dependencies": [], "risks": [], "architectural_notes": []}'


@pytest.mark.asyncio
async def test_a_request_is_saved_with_who_what_and_tokens(saved):
    with patch("app.inference.providers.ollama.OllamaProvider.generate", new=answer), \
         patch("app.routes.repo.supabase_vector.store_artifact", new_callable=AsyncMock):
        async with client() as http:
            response = await http.post("/summarize", json={"file": "owner/repo/a.py"},
                                       headers={"X-Context-Source": "mcp", "X-Context-Client": "claude-code"})
    assert response.status_code == 200
    row, = saved()
    assert (row["tool"], row["repo"], row["task"]) == ("summarize_file", "owner/repo", "owner/repo/a.py")
    assert (row["source"], row["client"], row["handled_by"], row["outcome"]) == ("mcp", "claude-code", "model", "completed")
    assert (row["tokens_in"], row["tokens_out"], row["model_calls"]) == (700, 30, 1)
    assert row["source_chars"] == 600 and row["returned_chars"] == len(response.content)
    sample = next(row for row in saved("samples") if row["kind"] == "inference")
    assert (sample["tokens_in"], sample["tokens_out"], sample["output_ms"]) == (700, 30, 1500.0)


@pytest.mark.asyncio
async def test_failures_are_saved_and_unknown_tokens_stay_unknown(saved):
    async with client() as http:
        await http.post("/summarize", json={"file": "owner/repo/missing.py"})
        with patch("app.inference.providers.ollama.OllamaProvider.generate", side_effect=httpx.ReadTimeout("slow")), \
             patch("app.routes.repo.supabase_vector.store_artifact", new_callable=AsyncMock):
            await http.post("/summarize", json={"file": "owner/repo/a.py"})
        await http.post("/summarize", content=b"not json")
    missing, timed_out, malformed = saved()
    assert (missing["outcome"], missing["reason"]) == ("failed", "HTTP 404")
    assert (timed_out["outcome"], timed_out["reason"]) == ("failed", "model error or timeout")
    assert timed_out["tokens_in"] is None
    assert (malformed["outcome"], malformed["reason"]) == ("failed", "HTTP 422")


@pytest.mark.asyncio
async def test_health_checks_and_polls_are_not_saved(saved):
    async with client() as http:
        with patch("app.routes.health.inference.list_models", new_callable=AsyncMock, return_value=[]):
            await http.get("/healthcheck")
        await http.get("/agents/run/status/agents-run-none")
        await http.get("/agents/tools")
    assert saved() == []
    assert [row["key"] for row in saved("samples")] == ["GET /agents/tools"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result, expected", [
    (AgentResult("It is 1.", 2, stopped_reason="final_answer", verification={"passed": True}, source_chars=5000),
     ("agent", "verified", "final_answer", 5000, 8)),
    (AgentResult("[NOT VERIFIED] 2", 3, tool_calls_made=[{"name": "grep"}], stopped_reason="verification_failed",
                 verification={"passed": False}, source_chars=900),
     ("agent", "rejected", "verification_failed", 900, 16)),
    (AgentResult("On 3 lines.", 0, verification={"passed": True, "method": "script"}),
     ("script", "verified", "final_answer", None, 11)),
])
async def test_agent_runs_save_one_row_when_they_end(saved, result, expected):
    with patch("app.routes.agents.agent_runner.run_agent", new=AsyncMock(return_value=result)), \
         patch("app.routes.agents.supabase_vector.store_artifact_record", new=AsyncMock(return_value=[])), \
         patch("app.routes.agents.supabase_vector.store_artifact", new_callable=AsyncMock):
        async with client() as http:
            run = (await http.post("/agents/run", json={"task": "What is x in owner/repo?"})).json()
    row, = saved()
    assert row["id"] == run["run_id"] and row["repo"] == "owner/repo" and row["source"] == "rest"
    assert tuple(row[key] for key in ("handled_by", "outcome", "reason", "source_chars", "returned_chars")) == expected


@pytest.mark.asyncio
async def test_a_crashed_run_is_saved_as_failed(saved):
    with patch("app.routes.agents.agent_runner.run_agent", side_effect=RuntimeError("boom")):
        async with client() as http:
            await http.post("/agents/run", json={"task": "What is x?"})
    row, = saved()
    assert (row["outcome"], row["reason"]) == ("failed", "error")


@pytest.mark.asyncio
async def test_question_text_can_be_left_out(saved, monkeypatch):
    monkeypatch.setattr(config, "METRICS_STORE_TASK_TEXT", False)
    async with client() as http:
        await http.post("/summarize", json={"file": "owner/repo/missing.py"})
    assert saved()[0]["task"] is None


def test_repositories_come_from_paths_then_text(saved, tmp_path):
    root = tmp_path / "repos"
    assert request_log.request_repos({"path": f"{root}/owner/repo/a.py"}) == ["owner/repo"]
    assert request_log.request_repos({"paths": ["owner/repo/a.py", "other/one/b"]}) == ["owner/repo", "other/one"]
    assert request_log.request_repos({"task": "Read and/or grep owner/repo/a.py"}) == ["owner/repo"]
    assert request_log.request_repos({"path": "/etc/passwd", "task": "see ../../etc"}) == []


def test_labels():
    diff = "diff --git a/x.py b/x.py\n+1\ndiff --git a/y.py b/y.py\n+2\n"
    assert request_log.describe({"diff": diff}) == "Diff of x.py and 1 more"
    assert len(request_log.label("word " * 100)) <= request_log.LABEL_CHARS


def test_an_older_database_gets_the_new_columns(tmp_path):
    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE samples (ts REAL, kind TEXT, key TEXT, duration_ms REAL, outcome TEXT, status_code INTEGER, size_bytes INTEGER)")
    old.execute("INSERT INTO samples VALUES (1, 'inference', 'chat:ollama:m', 5, 'success', NULL, NULL)")
    old.commit()
    old.close()
    for _ in range(2):   # the second open must not fail on columns that are already there
        conn = connect(path)
        row = dict(conn.execute("SELECT * FROM samples").fetchone())
        conn.close()
    assert row["key"] == "chat:ollama:m" and row["tokens_out"] is None


@pytest.mark.asyncio
async def test_steps_and_the_saved_report_are_kept(saved, monkeypatch):
    with patch("app.inference.providers.ollama.OllamaProvider.generate", new=answer), \
         patch("app.routes.repo.supabase_vector.store_artifact", new_callable=AsyncMock):
        async with client() as http:
            await http.post("/summarize", json={"file": "owner/repo/a.py"})
    row, = saved()
    step, = json.loads(row["steps"])
    assert (step["kind"], step["name"], step["tokens_in"], step["ok"]) == ("model", "Model call", 700, True)
    assert (config.OUTPUT_DIR / row["artifact"]).exists()


def test_steps_are_bounded_and_follow_the_text_setting(saved, monkeypatch):
    entry = request_log.start(request_log.RequestLog(id="r1", tool="t"))
    request_log.set_step("Check the answer")
    entry.add_model_call(5.0, True, 1, 1)
    for _ in range(request_log.MAX_STEPS + 5):
        entry.add_tool_call("grep", {"pattern": "x" * 5000}, "y" * 5000, 1.0, True)
    assert len(entry.steps) == request_log.MAX_STEPS
    assert entry.steps[0]["name"] == "Check the answer"
    assert len(entry.steps[1]["input"]) == len(entry.steps[1]["output"]) == request_log.DETAIL_CHARS
    monkeypatch.setattr(config, "METRICS_STORE_TASK_TEXT", False)
    entry.finish("completed")
    assert saved()[0]["steps"] is None
