import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config
from app.metrics import MetricsStore
from app.metrics_sink import MetricsSink, connect
from app.stats_collector import StatsCollector


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "metrics" / "metrics.sqlite3"
    monkeypatch.setattr(config, "METRICS_DB_PATH", path)
    return path


def test_sink_persists_samples_and_health_checks(db_path):
    sink = MetricsSink()
    sink.enable(True)
    sink.enqueue("request", "GET /find", 12.5, "success", status_code=200)
    sink.enqueue("mcp_tool", "load_context", 900.0, "timeout", size_bytes=321)
    sink.record_health_check("rest", True, 4.2, {"status": "ok"})
    sink.flush()

    conn = connect(db_path, readonly=True)
    samples = conn.execute("SELECT kind, key, duration_ms, outcome, status_code, size_bytes FROM samples ORDER BY kind").fetchall()
    checks = conn.execute("SELECT target, ok, latency_ms, detail_json FROM health_checks").fetchall()
    conn.close()

    assert [tuple(row) for row in samples] == [
        ("mcp_tool", "load_context", 900.0, "timeout", None, 321),
        ("request", "GET /find", 12.5, "success", 200, None),
    ]
    assert [tuple(row) for row in checks] == [("rest", 1, 4.2, '{"status":"ok"}')]


def test_disabled_sink_writes_nothing(db_path):
    sink = MetricsSink()
    sink.enable(False)
    sink.enqueue("request", "GET /find", 1.0, "success")
    sink.flush()
    assert not db_path.exists()


def test_sink_failure_never_raises(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setattr(config, "METRICS_DB_PATH", blocker / "metrics.sqlite3")
    sink = MetricsSink()
    sink.enable(True)
    sink.enqueue("request", "GET /find", 1.0, "success")
    sink.flush()  # must not raise
    assert sink._dropped == 1

    # Once the database is back, the count is saved once for the dashboard.
    good_path = tmp_path / "metrics.sqlite3"
    monkeypatch.setattr(config, "METRICS_DB_PATH", good_path)
    collector = StatsCollector(db_path=good_path, output_dir=tmp_path / "artifacts")
    assert collector.metrics_dropped() == 0
    for _ in range(2):
        sink.enqueue("request", "GET /find", 1.0, "success")
        sink.flush()
    assert collector.metrics_dropped() == 1
    assert sink._dropped == 0


def test_prune_failure_does_not_count_written_samples_as_dropped(db_path, monkeypatch):
    def broken_prune(self, conn):
        raise RuntimeError("prune failed")

    monkeypatch.setattr(MetricsSink, "_maybe_prune", broken_prune)
    sink = MetricsSink()
    sink.enable(True)
    sink.enqueue("request", "GET /find", 1.0, "success")
    sink.flush()
    assert sink._dropped == 0


def test_sink_prunes_rows_past_retention(db_path, monkeypatch):
    monkeypatch.setattr(config, "METRICS_RETENTION_DAYS", 1)
    sink = MetricsSink()
    sink.enable(True)
    sink._put("sample", (time.time() - 3 * 86400, "request", "GET /old", 1.0, "success", 200, None, None, None, None, None))
    sink._put("sample", (time.time(), "request", "GET /new", 1.0, "success", 200, None, None, None, None, None))
    sink.flush()

    conn = connect(db_path, readonly=True)
    keys = [row["key"] for row in conn.execute("SELECT key FROM samples")]
    conn.close()
    assert keys == ["GET /new"]


def test_metrics_record_calls_mirror_into_sink(db_path, monkeypatch):
    sink = MetricsSink()
    sink.enable(True)
    monkeypatch.setattr("app.metrics.sink", sink)
    m = MetricsStore()
    m.record_request("POST", "/agents/run/status/{run_id}", 503, 40.0)
    m.record_inference(operation="embed", provider="ollama", model="nomic", duration_ms=8.0, outcome="success")
    m.record_vector(operation="supabase_search", duration_ms=30.0, outcome="success")
    m.record_agent_run(kind="agents/run", duration_ms=9000.0, outcome="partial")
    sink.flush()

    conn = connect(db_path, readonly=True)
    rows = {(row["kind"], row["key"], row["outcome"]) for row in conn.execute("SELECT kind, key, outcome FROM samples")}
    conn.close()
    assert rows == {
        ("request", "POST /agents/run/status/{run_id}", "error"),
        ("inference", "embed:ollama:nomic", "success"),
        ("vector", "supabase_search", "success"),
        ("agent_run", "agents/run", "partial"),
    }


def test_default_metrics_db_path_sits_beside_artifacts():
    output_dir = Path("/tmp/context-store/artifacts")
    assert config.default_metrics_db_path(output_dir) == Path("/tmp/context-store/metrics/metrics.sqlite3")


def test_metrics_db_path_rejects_repo_internal_location():
    with pytest.raises(RuntimeError, match="METRICS_DB_PATH must be outside REPO_ROOT"):
        config._resolve_outside_repo("/tmp/repos/owner/repo/metrics.sqlite3", Path("/tmp/repos"), "METRICS_DB_PATH")
