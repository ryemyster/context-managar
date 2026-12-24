"""Tests for close_runs — callers keep, forget or mark wrong the runs they name, and nothing else."""

import json
import os
import sys
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config, supabase_vector as sv
from app.agent_runner import AgentResult
from app.main import app
from app.metrics_sink import MetricsSink
from app.routes import agents
from app.stats_collector import StatsCollector

RUN = "agents-run-" + "a" * 16
OTHER = "agents-run-" + "b" * 16


class FakeArchive:
    """The archive table behind PostgREST, keyed by path."""

    def __init__(self):
        self.rows = {f"agent_run://agents/run/{run}": [{"metadata": {}}, {"metadata": {}}] for run in (RUN, OTHER)}
        self.rows["context_note://context_note/context_note-1"] = [{"metadata": {}}]
        self.down = False

    def handle(self, request):
        if self.down:
            return httpx.Response(503)
        if "path" not in request.url.params:
            return httpx.Response(200, json=[])   # the availability check
        assert request.url.path == "/rest/v1/archive"
        operator, _, path = request.url.params["path"].partition(".")
        assert operator == "eq"   # never a pattern
        rows = self.rows.get(path, [])
        if request.method == "GET":
            return httpx.Response(200, json=rows[:1])
        if request.method == "DELETE":
            self.rows.pop(path, None)
        else:
            for row in rows:
                row.update(json.loads(request.content))
        return httpx.Response(204, headers={"content-range": f"*/{len(rows)}"})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    archive = FakeArchive()
    out = tmp_path / "out"
    (out / "records").mkdir(parents=True)
    for run in (RUN, OTHER):
        (out / "records" / f"{run}.json").write_text(json.dumps({
            "event_id": run, "tool": "agents/run", "status": "verified", "timestamp": "2026-12-24T10:00:00Z",
            "request": {"task": "q"}, "response": {"status": "verified", "stopped_reason": "final_answer"}}))
    sink = MetricsSink()
    sink.enable(True)
    monkeypatch.setattr(config, "OUTPUT_DIR", out)
    monkeypatch.setattr(config, "METRICS_DB_PATH", tmp_path / "m.sqlite3")
    monkeypatch.setattr(config, "SUPABASE_ARCHIVE_TABLE", "archive")
    monkeypatch.setattr(agents, "metrics_sink", sink)
    monkeypatch.setattr(agents, "_forgotten_runs", set())
    monkeypatch.setattr(sv, "_vector_ready", True)
    fake = httpx.AsyncClient(transport=httpx.MockTransport(archive.handle), base_url="http://db")
    monkeypatch.setattr(sv, "get_client", lambda: fake)
    archive.out, archive.sink = out, sink
    return archive


async def close(*runs, headers=None):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as http:
        return await http.post("/agents/run/close", json={"runs": list(runs)}, headers=headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", ["done", "wrong"])
async def test_only_the_named_run_is_forgotten(setup, verdict):
    response = await close({"run_id": RUN, "verdict": verdict})
    assert response.json() == {"closed": [{"run_id": RUN, "verdict": verdict, "result": "forgotten"}]}
    assert sorted(setup.rows) == [f"agent_run://agents/run/{OTHER}", "context_note://context_note/context_note-1"]
    assert (setup.out / "records" / f"{RUN}.json").exists()   # the dashboard can still show its trace


@pytest.mark.asyncio
async def test_keep_marks_every_row_so_the_purge_skips_it(setup):
    assert (await close({"run_id": RUN, "verdict": "keep"})).json()["closed"][0]["result"] == "kept"
    assert setup.rows[f"agent_run://agents/run/{RUN}"] == [{"metadata": {"keep": True}}] * 2
    assert setup.rows[f"agent_run://agents/run/{OTHER}"] == [{"metadata": {}}] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("run_id", [
    "*", "agents-run-*", "agents-run-" + "a" * 15, "context_note-1", "agents-issue-auditor-" + "a" * 16,
    RUN + "&path=like.*", "../" + RUN,
])
async def test_anything_but_one_exact_run_id_is_refused(setup, run_id):
    before = dict(setup.rows)
    assert (await close({"run_id": run_id, "verdict": "done"})).status_code == 422
    assert setup.rows == before


@pytest.mark.asyncio
async def test_running_unknown_and_unreachable(setup):
    record = setup.out / "records" / f"{RUN}.json"
    record.write_text(json.dumps({"status": "running"}))
    unknown = "agents-run-" + "c" * 16
    results = (await close({"run_id": RUN, "verdict": "done"}, {"run_id": unknown, "verdict": "done"})).json()["closed"]
    assert [run["result"] for run in results] == ["still_running", "not_found"]
    assert len(setup.rows) == 3
    setup.down = True
    assert (await close({"run_id": OTHER, "verdict": "done"})).json()["closed"][0]["result"] == "database_unavailable"


@pytest.mark.asyncio
async def test_a_run_closed_during_indexing_does_not_come_back(setup, monkeypatch):
    async def index(record_path, source_type):
        run_id = os.path.basename(record_path)[:-5]
        await close({"run_id": run_id, "verdict": "done"})
        setup.rows[f"agent_run://agents/run/{run_id}"] = [{"metadata": {}}]   # indexing finishes after the close
        return []

    result = AgentResult("a", 1, verification={"passed": True})
    with patch("app.routes.agents.agent_runner.run_agent", new=AsyncMock(return_value=result)), \
         patch("app.routes.agents.supabase_vector.store_artifact_record", new=index):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as http:
            run_id = (await http.post("/agents/run", json={"task": "q"})).json()["run_id"]
    assert f"agent_run://agents/run/{run_id}" not in setup.rows


@pytest.mark.asyncio
async def test_a_run_is_saved_once_and_a_diff_review_not_at_all(setup):
    result = AgentResult("a", 1, verification={"passed": True})
    with patch("app.routes.agents.agent_runner.run_agent", new=AsyncMock(return_value=result)), \
         patch.object(sv, "store_artifact_record", new=AsyncMock(return_value=[])) as record, \
         patch.object(sv, "store_artifact", new_callable=AsyncMock) as report, \
         patch("app.diff_reviewer.inference.generate_reasoning", new=AsyncMock(return_value='{"summary":"s","risks":[],"test_recommendations":[]}')):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as http:
            await http.post("/agents/run", json={"task": "q"})
            review = await http.post("/diff-summary", json={"diff": "diff --git a/x b/x\n+1\n"})
    record.assert_awaited_once()
    report.assert_not_called()
    assert os.path.exists(review.json()["written_to"])


@pytest.mark.asyncio
async def test_the_dashboard_counts_what_callers_said(setup):
    await close({"run_id": RUN, "verdict": "wrong", "note": "It reads\nthe wrong file."},
                {"run_id": OTHER, "verdict": "keep"}, headers={"X-Context-Client": "claude-code"})
    setup.sink.flush()
    collector = StatsCollector(output_dir=setup.out)
    data = collector.series("all", now=time.time() + 86400 * 400)
    assert data["summary"]["closed"] == {"keep": 1, "done": 0, "wrong": 1}
    assert data["summary"]["verified_but_wrong"] == 1
    assert any("passed 1 answer that turned out wrong" in item["title"] for item in data["attention"])
    trace = collector.trace(RUN)
    assert (trace["verdict"], trace["verdict_note"], trace["verdict_by"]) == ("wrong", "It reads the wrong file.", "claude-code")
