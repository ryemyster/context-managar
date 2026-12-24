import os
import re
import sys

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

import stats_server
from app import config
from app.metrics_sink import MetricsSink
from app.stats_collector import StatsCollector


@pytest.fixture
def server(tmp_path, monkeypatch):
    sink = MetricsSink()
    sink.enable(True)
    db = tmp_path / "metrics.sqlite3"
    monkeypatch.setattr(config, "METRICS_DB_PATH", db)
    monkeypatch.setattr(config, "STATS_LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "STATS_POLL_INTERVAL_S", 0)
    monkeypatch.setattr(stats_server, "sink", sink)
    monkeypatch.setattr(stats_server, "collector", StatsCollector(db_path=db, output_dir=tmp_path / "artifacts"))
    return sink


def _client(transport_handler=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=stats_server.app), base_url="http://localhost:9333")


@pytest.mark.asyncio
async def test_dashboard_and_api_routes(server):
    async with _client() as client:
        page = await client.get("/")
        overview = await client.get("/api/overview")
        series = await client.get("/api/series", params={"range": "30d"})
        bad = await client.get("/api/series", params={"range": "forever"})
        recent = await client.get("/api/requests", params={"range": "7d"})
        agent = await client.get("/api/agent")
        unknown = await client.get("/api/requests/agents-run-none")
        escape = await client.get("/api/requests/..%2F..%2Fetc%2Fpasswd")

    assert page.status_code == 200
    assert "<title>Context Engine</title>" in page.text
    assert overview.status_code == 200
    assert overview.json()["poll"]["interval_s"] == 0
    assert series.status_code == 200
    assert series.json()["range"] == "30d"
    assert bad.status_code == 400
    assert recent.json() == {"total": 0, "requests": []}
    assert agent.json()["harness"]["running"] == 0 and agent.json()["flows"] == []
    assert unknown.status_code == escape.status_code == 404


@pytest.mark.asyncio
async def test_probes_record_health_checks(server):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/healthcheck":
            return httpx.Response(503, json={"ok": False, "reason": "ollama unreachable"})
        if request.url.path == "/health":
            return httpx.Response(200, json={
                "status": "degraded",
                "vector_row_count": 7,
                "checks": {"vector_store": {"ok": True, "round_trip": {"latency_ms": 12.5}}, "supabase": {"ok": False}},
            })
        if request.url.path == "/mcp":
            return httpx.Response(406)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await stats_server.probe_rest(client)
        await stats_server.probe_mcp(client)
        await stats_server.probe_rest_deep(client)
    server.flush()

    health = stats_server.collector.latest_health()
    assert health["rest"]["ok"] is False
    assert health["mcp"]["ok"] is True  # 406 still proves the transport is serving
    assert health["rest_deep"]["ok"] is False
    assert health["rest_deep"]["detail"]["vector_row_count"] == 7
    assert health["rest_deep"]["detail"]["components"]["vector_store"] == {"ok": True, "latency_ms": 12.5}


@pytest.mark.asyncio
async def test_probe_records_connection_failure(server):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await stats_server.probe_rest(client)
    server.flush()
    assert stats_server.collector.latest_health()["rest"] == {
        "ok": False,
        "checked_at": stats_server.collector.latest_health()["rest"]["checked_at"],
        "latency_ms": stats_server.collector.latest_health()["rest"]["latency_ms"],
        "detail": {"error": "ConnectError"},
    }


@pytest.mark.asyncio
async def test_page_uses_only_its_own_files(server):
    async with _client() as client:
        page = (await client.get("/")).text
        script = await client.get("/static/app.js")
        style = await client.get("/static/app.css")
    assert script.status_code == style.status_code == 200
    for text in (page, script.text.replace("http://www.w3.org/2000/svg", ""), style.text):
        assert "http://" not in text and "https://" not in text
    # The policy blocks inline code, so any in the page would silently not run.
    policy = script.headers["content-security-policy"]
    assert "unsafe-inline" not in policy and "default-src 'none'" in policy
    assert "<style" not in page and " style=" not in page and "onclick" not in page


@pytest.mark.asyncio
async def test_every_element_the_script_fills_exists(server):
    """The page and the script are separate files; a renamed id would leave a blank card."""
    async with _client() as client:
        page = (await client.get("/")).text
        script = (await client.get("/static/app.js")).text
    used = set(re.findall(r'(?:\$|fill|bars|columns|lines)\("([a-z-]+)"[,)]', script))
    present = set(re.findall(r'id="([a-z-]+)"', page))
    assert len(used) > 25
    assert used - present == set()


@pytest.mark.asyncio
async def test_other_host_names_are_refused_without_a_password(server):
    async with _client() as client:
        for path in ("/", "/api/requests"):
            assert (await client.get(path, headers={"Host": "evil.example"})).status_code == 403


@pytest.mark.asyncio
async def test_password_protects_everything(server, monkeypatch):
    monkeypatch.setattr(config, "STATS_PASSWORD", "s3cret")
    async with _client() as client:
        for path in ("/", "/static/app.js", "/api/overview", "/api/requests"):
            assert (await client.get(path)).status_code == 401
            assert (await client.get(path, auth=("any", "wrong"))).status_code == 401
            assert (await client.get(path, auth=("any", "s3cret"), headers={"Host": "stats.example"})).status_code == 200
        assert (await client.get("/", headers={"Authorization": "Basic %%%"})).status_code == 401


def test_it_will_not_serve_other_machines_without_a_password(monkeypatch):
    assert stats_server.startup_problem() is None
    monkeypatch.setattr(config, "STATS_HOST", "0.0.0.0")
    assert "STATS_PASSWORD" in stats_server.startup_problem()
    monkeypatch.setattr(config, "STATS_PASSWORD", "s3cret")
    assert stats_server.startup_problem() is None
