import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config
from app.metrics_sink import MetricsSink
from app.request_log import agent_outcome
from app.stats_collector import ArtifactIndex, StatsCollector, bucket_start, range_start, saved_tokens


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


def test_agent_outcomes():
    assert agent_outcome("verified", "final_answer") == "verified"
    assert agent_outcome("partial", "verification_failed") == "rejected"
    assert agent_outcome("partial", "max_iterations") == "incomplete"
    assert agent_outcome("insufficient_evidence", None) == "completed"
    assert agent_outcome("error", "error") == "failed"
    assert agent_outcome("running", None) == "running"


def test_saved_tokens_counts_only_answers_that_held_up():
    row = {"source_chars": 8000, "returned_chars": 400, "outcome": "verified"}
    assert saved_tokens(row) == 1900
    assert saved_tokens({**row, "outcome": "rejected"}) == -100   # the caller paid for a bad answer
    assert saved_tokens({**row, "source_chars": 0}) == -100
    assert saved_tokens({**row, "source_chars": None}) is None    # no saving is claimed


def test_days_start_at_the_viewers_midnight():
    evening = datetime(2026, 12, 24, 1, 30, tzinfo=timezone.utc).timestamp()   # Dec 23, 6:30 PM in UTC-7
    day = bucket_start(evening, 86400, -7 * 3600)
    assert datetime.fromtimestamp(day, tz=timezone.utc) == datetime(2026, 12, 23, 7, tzinfo=timezone.utc)


def test_range_start_rejects_unknown_range():
    with pytest.raises(ValueError):
        range_start("12y")


def _request(sink, **values):
    sink.record_request({
        "id": f"r{values['ts']}", "tool": "investigate_codebase", "source": "mcp", "client": "claude-code",
        "handled_by": "agent", "outcome": "verified", "duration_ms": 1000.0, "queue_ms": 0.0, "model_ms": 900.0,
        "model_calls": 2, "tokens_in": 100, "tokens_out": 10, **values,
    })


def test_summary_and_groups_from_the_request_log(store):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    _request(sink, ts=now - 500, repo="owner/repo", source_chars=8000, returned_chars=400)
    _request(sink, ts=now - 400, repo="owner/repo", source_chars=4000, returned_chars=400,
             outcome="rejected", reason="verification_failed", duration_ms=3000.0)
    _request(sink, ts=now - 300, repo="owner/repo", source_chars=4000, returned_chars=400, handled_by="script",
             model_calls=0, tokens_in=0, tokens_out=0, duration_ms=10.0)
    _request(sink, ts=now - 200, tool="review_diff", handled_by="model", outcome="completed", client=None,
             source_chars=None, returned_chars=900, tokens_in=None, tokens_out=None)
    sink.flush()

    data = StatsCollector(db_path=db, output_dir=root).series("24h", now=now)
    summary = data["summary"]
    assert summary["requests"] == 4 and summary["questions"] == 3
    assert summary["outcomes"] == {"verified": 2, "completed": 1, "rejected": 1, "incomplete": 0, "failed": 0}
    assert summary["saved_tokens"] == 1900 - 100 + 900
    # The three numbers on the Savings tab add up.
    assert summary["source_tokens"] - summary["returned_tokens"] == summary["saved_tokens"]
    assert summary["saved_from"] == 3 and summary["saved_usd"] is None
    assert summary["tokens_in"] == 200 and summary["tokens_out"] == 20
    assert summary["verified_rate"] == 0.5   # agent answers only; the script needs no check
    assert summary["script_rate"] == round(1 / 3, 4)
    assert summary["question_p50_ms"] == 1000.0
    assert data["stop_reasons"] == [("verification_failed", 1)]
    assert [(tool["name"], tool["requests"], tool["problems"]) for tool in data["tools"]] == [
        ("investigate_codebase", 3, 1), ("review_diff", 1, 0)]
    assert data["tools"][1]["saved_tokens"] is None
    assert {repo["name"]: repo["requests"] for repo in data["repos"]} == {"owner/repo": 3, "unknown": 1}
    assert sum(sum(bucket["outcomes"].values()) for bucket in data["trend"]) == 4
    assert data["previous"] is None


def test_savings_in_dollars_need_a_price(store, monkeypatch):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    _request(sink, ts=now - 5, source_chars=4_000_000, returned_chars=0)
    sink.flush()
    monkeypatch.setattr(config, "STATS_INPUT_PRICE_PER_M", 3.0)
    assert StatsCollector(db_path=db, output_dir=root).series("24h", now=now)["summary"]["saved_usd"] == 3.0


def test_requests_from_before_the_log_keep_unknown_values_unknown(store):
    root, db = store
    now = time.time()
    t0 = now - 3600
    _write_event(root, "agents-run-a", "agents/run", "running", t0)
    _write_event(root, "agents-run-a", "agents/run", "partial", t0 + 90)
    _write_record(root, "agents-run-a", "agents/run", t0 + 90,
                  {"task": "Why?", "required_paths": ["owner/repo/src/a.py"]},
                  {"status": "partial", "stopped_reason": "verification_failed"}, status="partial")
    # The MCP copy of the same run must not count as a second request.
    _write_record(root, "mcp-investigate_codebase-a", "mcp/investigate_codebase", t0 + 91, {"task": "Why?"}, {})
    _write_event(root, "agents-run-old", "agents/run", "running", now - 3 * 86400)
    sink = MetricsSink()
    sink.enable(True)
    for key, code in (("POST /diff-summary", 200), ("POST /find", 422), ("GET /healthcheck", 200)):
        sink.enqueue("request", key, 500.0, "success", status_code=code)
    sink.flush()

    collector = StatsCollector(db_path=db, output_dir=root)
    data = collector.series("24h", now=now + 5)
    assert {tool["name"]: tool["requests"] for tool in data["tools"]} == {
        "investigate_codebase": 1, "review_diff": 1, "find_in_code": 1}
    assert data["summary"]["outcomes"]["rejected"] == 1 and data["summary"]["outcomes"]["failed"] == 1
    assert data["summary"]["question_p50_ms"] == 90000.0
    assert data["summary"]["saved_tokens"] is None and data["summary"]["tokens_in"] is None

    recent = collector.recent_requests("24h", now=now + 5)
    assert recent["total"] == 3
    assert recent["requests"][-1]["task"] == "Why?" and recent["requests"][-1]["repo"] == "owner/repo"

    overview = collector.overview(now=now)
    assert [run["event_id"] for run in overview["stuck_runs"]] == ["agents-run-old"]
    assert str(root) not in json.dumps(overview)   # no local paths leave the server


def test_attention_names_what_needs_a_look(store):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    for n in range(6):
        _request(sink, ts=now - 60 - n, outcome="rejected" if n else "verified")
    sink._put("health", (now - 5, "rest", 0, 5.0, None))
    sink.flush()
    items = StatsCollector(db_path=db, output_dir=root).series("24h", now=now)["attention"]
    assert items[0]["level"] == "critical" and items[0]["title"] == "The REST service is down"
    assert any("17% of agent answers" in item["title"] for item in items)


def test_another_large_model_in_memory_is_reported(store):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()

    def titles(size):
        sink._put("health", (now - 5, "rest_deep", 1, 5.0, json.dumps({"other_models": {"big:9b": size}})))
        sink.flush()
        return [item["title"] for item in StatsCollector(db_path=db, output_dir=root).series("24h", now=now)["attention"]]

    assert "Another model is using this Mac's memory" not in titles(500_000_000)
    now += 1
    assert "Another model is using this Mac's memory" in titles(8_400_000_000)


def test_event_log_is_parsed_incrementally(store, monkeypatch):
    root, _ = store
    monkeypatch.setattr("app.stats_collector.REFRESH_TTL_S", 0)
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


def test_models_indexing_and_uptime(store):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    sink.enqueue("inference", "chat:ollama:small:4b", 2000.0, "success",
                 tokens_in=900, tokens_out=50, output_ms=1000.0, load_ms=3000.0)
    sink.enqueue("inference", "reasoning:ollama:small:4b", 9000.0, "timeout")
    sink.enqueue("inference", "embed:ollama:nomic", 5.0, "success")
    sink.enqueue("vector", "supabase_upsert_chunk", 50.0, "error")
    for offset, ok in [(500, True), (400, False), (300, False), (200, True)]:
        sink._put("health", (now - offset, "rest", 1 if ok else 0, 5.0, None))
    sink._put("health", (now - 100, "rest_deep", 1, 300.0, json.dumps({"status": "ok", "vector_row_count": 42})))
    sink.flush()

    collector = StatsCollector(db_path=db, output_dir=root)
    data = collector.series("24h", now=now + 1)
    assert data["models"] == [{
        "model": "small:4b", "calls": 2, "timeouts": 1, "errors": 0, "p50_ms": 5500.0, "p95_ms": 8650.0,
        "tokens_in": 900, "tokens_out": 50, "tokens_per_s": 50.0, "cold_loads": 1,
    }]
    assert {step["key"]: step["failures"] for step in data["indexing"]} == {"embed": 0, "supabase_upsert_chunk": 1}

    rest = data["uptime"]["rest"]
    assert rest["checks"] == 4 and rest["uptime_pct"] == 50.0
    assert len(rest["incidents"]) == 1 and rest["incidents"][0]["checks"] == 2
    assert [point["rows"] for point in data["vector_rows"]] == [42]

    health = collector.latest_health()
    assert health["rest"]["ok"] is True
    assert health["rest_deep"]["detail"]["vector_row_count"] == 42


def test_collector_tolerates_missing_db_and_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATS_LOG_DIR", tmp_path / "logs")
    collector = StatsCollector(db_path=tmp_path / "missing.sqlite3", output_dir=tmp_path / "nothing")
    data = collector.series("7d")
    assert data["summary"]["requests"] == 0
    assert data["log_start"] is None and data["attention"] == []
    assert collector.overview()["health"] == {}


def test_trace_joins_the_log_the_record_and_the_steps(store, monkeypatch):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    steps = [{"kind": "model", "name": "Choose the next step", "at_ms": 0, "ms": 900, "ok": True, "tokens_in": 10, "tokens_out": 2},
             {"kind": "tool", "name": "read_file", "at_ms": 900, "ms": 3, "ok": True, "input": "{}", "output": "x = 1"}]
    _request(sink, ts=now - 60, id="agents-run-a", outcome="rejected", reason="verification_failed",
             source_chars=0, returned_chars=40, steps=json.dumps(steps))
    _request(sink, ts=now - 50, id="req-1", tool="review_diff", handled_by="model", outcome="completed", artifact="diff-1.md")
    sink.flush()
    _write_record(root, "agents-run-a", "agents/run", now - 1, {"task": "Why? " * 100}, {
        "status": "partial", "final_answer": "Because.", "warnings": ["w"],
        "verification": {"passed": False, "rationale": "No evidence.", "unsupported_claims": ["Because"]}}, status="partial")
    (root / "diff-1.md").write_text("# Diff Summary")
    os.utime(root / "diff-1.md", (now - 49, now - 49))

    collector = StatsCollector(db_path=db, output_dir=root)
    trace = collector.trace("agents-run-a")
    assert trace["task"] == "Why? " * 100   # the whole question, not the short label
    assert trace["answer"] == "Because." and trace["steps"] == steps
    assert trace["check"] == {"passed": False, "reason": "No evidence.", "unsupported": ["Because"]}
    assert trace["saved_tokens"] == -10
    assert collector.trace("req-1")["answer"] == "# Diff Summary"
    os.utime(root / "diff-1.md")   # a later request wrote the same file
    assert collector.trace("req-1")["answer"] is None
    assert collector.trace("nope") is None and collector.trace("../agents-run-a") is None

    monkeypatch.setattr(config, "METRICS_STORE_TASK_TEXT", False)
    hidden = collector.trace("agents-run-a")
    assert hidden["text_off"] is True and "answer" not in hidden and hidden["steps"] == []


def test_agent_view_counts_callers_tools_and_flows(store):
    root, db = store
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    steps = json.dumps([
        {"kind": "model", "name": "Choose the next step", "ms": 1000, "ok": True, "tokens_in": 10, "tokens_out": 2},
        {"kind": "tool", "name": "read_file", "ms": 4, "ok": True},
        {"kind": "tool", "name": "read_file", "ms": 6, "ok": False},
        {"kind": "note", "name": "The check rejected the answer", "ms": 0},
    ])
    for n in range(2):
        _request(sink, ts=now - 60 - n, id=f"agents-run-{n}", steps=steps)
    _request(sink, ts=now - 30, id="agents-run-s", handled_by="script", model_calls=0)
    _request(sink, ts=now - 20, id="req-1", tool="review_diff", source="rest", client=None, handled_by="model", outcome="completed",
             steps=json.dumps([{"kind": "model", "name": "Review part 1 of 2: a.py", "ms": 5, "ok": True}]))
    sink.flush()
    # A run from before the log: its tools count, without times. A script run is not an agent run.
    old = now - 3600
    for name, tool in (("old", "grep"), ("oldscript", "find_name")):
        _write_event(root, f"agents-run-{name}", "agents/run", "running", old)
        _write_record(root, f"agents-run-{name}", "agents/run", old + 9, {"task": "q"},
                      {"status": "verified", "tool_calls_made": [{"name": tool, "result": "[no matches]"}]}, status="verified")
    _write_event(root, "agents-run-now", "agents/run", "running", now - 5)
    _write_event(root, "agents-run-next", "agents/run", "running", now - 4)

    collector = StatsCollector(db_path=db, output_dir=root)
    view = collector.agent_view("24h", now=now)
    tools = {tool["name"]: tool for tool in view["agent_tools"]}
    assert (tools["read_file"]["calls"], tools["read_file"]["failures"], tools["read_file"]["requests"]) == (4, 2, 2)
    assert tools["read_file"]["p50_ms"] == 5.0
    assert (tools["grep"]["calls"], tools["grep"]["timed"], tools["grep"]["p50_ms"]) == (1, 0, None)
    assert tools["update_plan"]["enabled"] is False and tools["update_plan"]["calls"] == 0
    assert view["agent_steps"][0]["calls"] == 2 and view["agent_steps"][0]["tokens_in"] == 20
    assert view["handlers"]["agent"]["requests"] == 3 and view["handlers"]["script"]["requests"] == 2
    assert {(client["source"], client["name"]): client["requests"] for client in view["clients"]} == {
        ("mcp", "claude-code"): 3, ("rest", "unknown"): 1}
    top = view["flows"][0]
    assert (top["client"], top["handled_by"], top["steps"], top["requests"]) == ("claude-code", "agent", ["read_file"], 2)
    harness = view["harness"]
    assert (harness["running"], harness["waiting"]) == (1, 1) and harness["tool_calls_per_run"] == round(5 / 3, 1)

    recent = {row["id"]: row["steps_used"] for row in collector.recent_requests("24h", now=now)["requests"]}
    assert recent["agents-run-0"] == ["Choose the next step", "read_file"] and recent["agents-run-old"] == ["grep"]


def test_model_step_names_match_the_ones_recorded():
    """The tree looks steps up by name; a renamed step would silently show zero calls."""
    from pathlib import Path as P

    from app import stats_collector
    source = (P(stats_collector.__file__).parent / "inference" / "service.py").read_text()
    for name in stats_collector.AGENT_MODEL_STEPS:
        assert f'request_log.set_step("{name}")' in source


def _database_history(sink, now, sizes_mb):
    """One check a day before today, oldest first."""
    for days, size in zip(range(len(sizes_mb), 0, -1), sizes_mb):
        sink._put("health", (now - days * 86400, "rest_deep", 1, 1.0, json.dumps({"database": {
            "database_bytes": size * 1024 * 1024, "code": {"rows": 1}, "archive": {"rows": 1}}})))


@pytest.mark.parametrize("before, growth_mb", [
    ([170, 175, 283, 285, 287, 289], 2),     # one day a large project was indexed
    ([318, 170, 172, 174, 176, 178], 2),     # one day a purge gave space back
    ([290, 290, 290, 290, 290, 290], 0),
    ([170, 175, 283], None),                 # too few days to say anything
])
def test_one_unusual_day_does_not_change_the_forecast(store, monkeypatch, before, growth_mb):
    root, db = store
    monkeypatch.setattr(config, "SUPABASE_DB_LIMIT_MB", 500)
    mb = 1024 * 1024
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    _database_history(sink, now, before)
    sink._put("health", (now - 5, "rest_deep", 1, 1.0, json.dumps({"database": {
        "database_bytes": (before[-1] + (growth_mb or 0)) * mb, "code": {"rows": 1}, "archive": {"rows": 1}}})))
    sink.flush()
    data = StatsCollector(db_path=db, output_dir=root).series("24h", now=now)
    assert data["database"]["growth_bytes_per_day"] == (None if growth_mb is None else growth_mb * mb)
    assert not any("fills up" in item["title"] for item in data["attention"])


def test_views_asked_for_together_read_the_files_once(store, monkeypatch):
    root, db = store
    now = time.time()
    for n in range(20):
        _write_record(root, f"agents-run-{n}", "agents/run", now, {"task": "q"}, {})
    collector = StatsCollector(db_path=db, output_dir=root)
    reads = []
    original = ArtifactIndex._summarize_record
    monkeypatch.setattr(ArtifactIndex, "_summarize_record", staticmethod(lambda record, path: (reads.append(path), original(record, path))[1]))
    with ThreadPoolExecutor(4) as pool:
        for job in [pool.submit(collector.overview), pool.submit(collector.series, "24h"), pool.submit(collector.agent_view, "24h")]:
            job.result()
    assert len(reads) == 20


@pytest.mark.parametrize("used_mb, title", [(318, None), (410, "The database is 82% full"), (490, "The database is 98% full")])
def test_database_space_growth_and_warning(store, monkeypatch, used_mb, title):
    root, db = store
    monkeypatch.setattr(config, "SUPABASE_DB_LIMIT_MB", 500)
    mb = 1024 * 1024
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    _database_history(sink, now, [used_mb - days for days in range(6, 0, -1)])   # 1 MB a day
    sink._put("health", (now - 5, "rest_deep", 1, 1.0, json.dumps({"database": {
        "database_bytes": used_mb * mb,
        "code": {"table": "c", "rows": 100, "data_bytes": 5 * mb, "index_bytes": 5 * mb, "rows_last_7_days": 0},
        "archive": {"table": "a", "rows": 1000, "data_bytes": 60 * mb, "index_bytes": 40 * mb, "rows_last_7_days": 70,
                    "throwaway": [{"kind": "Agent runs", "rows": 600, "older": {"30": 500, "90": 100}}]},
    }})))
    sink.flush()
    data = StatsCollector(db_path=db, output_dir=root).series("24h", now=now)
    space = data["database"]
    assert space["growth_bytes_per_day"] == mb
    assert space["days_left"] == 500 - used_mb
    assert space["throwaway"] == [{"kind": "Agent runs", "rows": 600, "older": {"30": 500, "90": 100}, "bytes": 60 * mb}]
    assert (space["throwaway_old_rows"], space["throwaway_old_bytes"], space["kept_rows"]) == (500, 50 * mb, 400)
    assert data["database_sizes"][-1]["bytes"] == used_mb * mb
    titles = [item["title"] for item in data["attention"]]
    assert (title in titles) if title else titles == []


def test_database_warning_can_be_turned_off(store, monkeypatch):
    root, db = store
    monkeypatch.setattr(config, "SUPABASE_DB_LIMIT_MB", 0)
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    # The size function is not installed: no sizes, so nothing is claimed about space.
    sink._put("health", (now - 5, "rest_deep", 1, 1.0, json.dumps({"database": {
        "database_bytes": None, "code": {"rows": 1}, "archive": {"rows": 1}}})))
    sink.flush()
    space = StatsCollector(db_path=db, output_dir=root).series("24h", now=now)["database"]
    assert space["used_rate"] is None and space["limit_bytes"] is None and space["days_left"] is None


def test_space_left_by_a_purge_is_not_counted_as_growth(store, monkeypatch):
    root, db = store
    monkeypatch.setattr(config, "SUPABASE_DB_LIMIT_MB", 500)
    mb = 1024 * 1024
    sink = MetricsSink()
    sink.enable(True)
    now = time.time()
    # 100 rows of 1 MB were left after deleting 100 more; the table is still 200 MB.
    _database_history(sink, now, [300 - 10 * days for days in range(6, 0, -1)])
    sink._put("health", (now - 5, "rest_deep", 1, 1.0, json.dumps({"database": {
        "database_bytes": 300 * mb,
        "code": {"table": "c", "rows": 100, "data_bytes": 60 * mb, "index_bytes": 40 * mb, "rows_last_7_days": 0},
        "archive": {"table": "a", "rows": 100, "data_bytes": 100 * mb, "index_bytes": 100 * mb, "rows_last_7_days": 70},
    }})))
    sink.flush()
    space = StatsCollector(db_path=db, output_dir=root).series("24h", now=now)["database"]
    assert space["growth_bytes_per_day"] == 10 * mb
    assert space["reusable_bytes"] == 100 * mb
    assert space["days_left"] == 30   # 200 MB under the limit and 100 MB to refill
