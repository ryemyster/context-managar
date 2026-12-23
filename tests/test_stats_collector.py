import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config
from app.metrics_sink import MetricsSink
from app.stats_collector import ArtifactIndex, StatsCollector, classify_run, range_start


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_event(root: Path, event_id: str, tool: str, status: str, ts: float) -> None:
    with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event_id": event_id, "tool": tool, "status": status, "timestamp": _iso(ts)}) + "\n")


def _write_record(root: Path, event_id: str, tool: str, ts: float, request: dict, response: dict, status: str = "complete") -> None:
    (root / "records").mkdir(parents=True, exist_ok=True)
    record = {"event_id": event_id, "tool": tool, "status": status, "timestamp": _iso(ts), "request": request, "response": response}
    (root / "records" / f"{event_id}.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    root.mkdir()
    db = tmp_path / "metrics" / "metrics.sqlite3"
    monkeypatch.setattr(config, "METRICS_DB_PATH", db)
    monkeypatch.setattr(config, "STATS_LOG_DIR", tmp_path / "logs")
    return root, db


def test_classify_run_buckets():
    assert classify_run({"verification_passed": True, "work_status": "partial"}) == "verified"
    assert classify_run({"work_status": "partial"}) == "partial"
    assert classify_run({"status": "max_iterations"}) == "partial"
    assert classify_run({"status": "complete"}) == "unverified"
    assert classify_run({"status": "running"}) == "running"
    assert classify_run({"work_status": "failed"}) == "failed"


def test_range_start_rejects_unknown_range():
    with pytest.raises(ValueError):
        range_start("12y")


def test_usage_impact_and_run_durations_from_artifacts(store):
    root, db = store
    now = time.time()
    t0 = now - 3600
    _write_event(root, "agents-run-a", "agents/run", "running", t0)
    _write_event(root, "agents-run-a", "agents/run", "partial", t0 + 90)
    _write_event(root, "agents-run-b", "agents/run", "running", t0 + 10)
    _write_event(root, "agents-run-b", "agents/run", "complete", t0 + 40)
    _write_event(root, "mcp-load_context-x", "mcp/load_context", "complete", t0 + 50)
    _write_event(root, "context_note-n", "context_note", "complete", t0 + 60)
    _write_event(root, "agents-run-old", "agents/run", "running", now - 3 * 86400)

    _write_record(root, "agents-run-a", "agents/run", t0 + 90,
                  {"task": "x", "required_paths": ["owner/repo/src/a.py"]},
                  {"status": "partial", "verification": {"passed": None}, "evidence_coverage": {"complete": True}, "memory_context_used": True},
                  status="partial")
    _write_record(root, "agents-run-b", "agents/run", t0 + 40,
                  {"task": "y"},
                  {"status": "verified", "verification": {"passed": True}, "evidence_coverage": {"complete": False}})
    _write_record(root, "mcp-load_context-x", "mcp/load_context", t0 + 50,
                  {"paths": ["owner/repo/src", "other/thing/lib"]}, {"summary": "s" * 400})
    _write_record(root, "context_note-n", "context_note", t0 + 60,
                  {"repo": "owner/repo", "scope": "repo", "source": "test", "title": "t", "content": "c"}, {})

    collector = StatsCollector(db_path=db, output_dir=root)
    data = collector.series("24h", now=now)

    usage = data["usage"]
    assert usage["total_calls"] == 4  # the 3-day-old run is outside 24h
    assert usage["by_tool"]["agents/run"] == 2
    assert {row["repo"] for row in usage["top_repos"]} == {"owner/repo", "other/thing"}
    assert sum(sum(bucket["counts"].values()) for bucket in usage["series"]) == 4

    impact = data["impact"]
    assert impact["runs_total"] == 2
    assert impact["outcomes"]["verified"] == 1
    assert impact["outcomes"]["partial"] == 1
    assert impact["verification"] == {"attempted": 1, "passed": 1, "pass_rate": 1.0, "unavailable": 1}
    assert impact["evidence_complete_rate"] == 0.5
    assert impact["memory_use_rate"] == 0.5
    assert impact["context_notes"]["total"] == 1
    assert impact["offloaded_tokens_est"] > 100

    durations = data["agent_run_duration"]["summary"]
    assert durations["count"] == 2
    assert durations["max_ms"] == 90000.0

    overview = collector.overview(now=now)
    assert [run["event_id"] for run in overview["stuck_runs"]] == ["agents-run-old"]
    assert overview["storage"]["records"] == 4


def test_event_log_is_parsed_incrementally(store):
    root, _ = store
    now = time.time()
    index = ArtifactIndex(root)
    _write_event(root, "e1", "context", "complete", now)
    index.refresh()
    assert set(index.first_seen) == {"e1"}
    _write_event(root, "e2", "context", "complete", now)
    index.refresh()
    assert set(index.first_seen) == {"e1", "e2"}
    # a partial trailing line is left for the next refresh
    with (root / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"event_id": "e3"')
    index.refresh()
    assert "e3" not in index.first_seen


def test_latency_uptime_and_incidents_from_metrics_db(store, monkeypatch):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    rows = [
        (now - 600, "mcp_tool", "investigate_codebase", 1000.0, "success", None, 2000),
        (now - 500, "mcp_tool", "investigate_codebase", 3000.0, "timeout", None, None),
        (now - 400, "request", "GET /healthcheck", 2.0, "success", 200, None),
        (now - 300, "request", "POST /context", 9000.0, "success", 200, None),
        (now - 200, "vector", "supabase_upsert_chunk", 50.0, "success", None, None),
    ]
    for row in rows:
        sink._put("sample", row)
    for offset, ok in [(500, True), (400, False), (300, False), (200, True)]:
        sink._put("health", (now - offset, "rest", 1 if ok else 0, 5.0, None))
    sink._put("health", (now - 100, "rest_deep", 1, 300.0, json.dumps({"status": "ok", "vector_row_count": 42})))
    sink.flush()

    collector = StatsCollector(db_path=db, output_dir=root)
    data = collector.series("24h", now=now)

    mcp = data["latency"]["series"]["mcp_tool"][0]
    assert mcp["key"] == "investigate_codebase"
    assert mcp["count"] == 2 and mcp["timeout_count"] == 1 and mcp["error_rate"] == 0.5

    requests = data["latency"]["series"]["request"]
    assert [entry["key"] for entry in requests] == ["POST /context", "GET /healthcheck"]  # monitoring sorts last
    assert requests[1]["monitoring"] is True
    assert data["latency"]["slow_request_count"] == 1  # POST /context only

    trend_counts = sum(point["count"] for point in data["latency"]["trend"]["request"])
    assert trend_counts == 1  # healthcheck polls excluded from the trend

    rest = data["uptime"]["rest"]
    assert rest["checks"] == 4 and rest["uptime_pct"] == 50.0
    assert len(rest["incidents"]) == 1 and rest["incidents"][0]["checks"] == 2

    assert data["sync"]["vector_rows"][0]["rows"] == 42
    assert [entry["key"] for entry in data["sync"]["indexing"]] == ["supabase_upsert_chunk"]

    health = collector.latest_health()
    assert health["rest"]["ok"] is True
    assert health["rest_deep"]["detail"]["vector_row_count"] == 42


def test_collector_tolerates_missing_db_and_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATS_LOG_DIR", tmp_path / "logs")
    collector = StatsCollector(db_path=tmp_path / "missing.sqlite3", output_dir=tmp_path / "nothing")
    data = collector.series("7d")
    assert data["usage"]["total_calls"] == 0
    assert data["metrics_since"] is None
    assert collector.overview()["health"] == {}
