#!/usr/bin/env python3
"""
stats_server.py — local stats dashboard for context-engine (127.0.0.1:9333).

A separate process from the REST service on purpose: a dashboard hosted by the
service it monitors cannot report that service being down. It polls REST and MCP
health, persists the results through metrics_sink, and serves an HTML page plus
two JSON endpoints built by stats_collector.

    GET /                         dashboard
    GET /api/overview             current health, stuck runs, storage
    GET /api/series?range=7d      uptime, latency, sync, usage, impact
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

sys.path.insert(0, os.path.dirname(__file__))
from app import config
from app.logger import log
from app.metrics_sink import sink
from app.stats_collector import RANGES_S, StatsCollector

DASHBOARD_HTML = Path(__file__).parent / "app" / "templates" / "stats_dashboard.html"
REST_TIMEOUT_S = 10.0
DEEP_TIMEOUT_S = 90.0

collector = StatsCollector()


def _headers() -> dict[str, str]:
    return {"X-API-Key": config.CONTEXT_ENGINE_API_KEY} if config.CONTEXT_ENGINE_API_KEY else {}


async def probe_rest(client: httpx.AsyncClient) -> None:
    started = time.monotonic()
    try:
        response = await client.get(f"{config.STATS_REST_URL}/healthcheck", headers=_headers(), timeout=REST_TIMEOUT_S)
        ok = response.status_code == 200
        detail = {"status_code": response.status_code}
        if not ok:
            detail["reason"] = response.text[:200]
    except httpx.HTTPError as exc:
        ok, detail = False, {"error": type(exc).__name__}
    sink.record_health_check("rest", ok, (time.monotonic() - started) * 1000, detail)


async def probe_mcp(client: httpx.AsyncClient) -> None:
    """MCP Streamable HTTP rejects a plain GET (406), which still proves the transport is serving."""
    started = time.monotonic()
    try:
        response = await client.get(config.STATS_MCP_URL, timeout=REST_TIMEOUT_S)
        ok = response.status_code < 500
        detail = {"status_code": response.status_code}
    except httpx.HTTPError as exc:
        ok, detail = False, {"error": type(exc).__name__}
    sink.record_health_check("mcp", ok, (time.monotonic() - started) * 1000, detail)


async def probe_rest_deep(client: httpx.AsyncClient) -> None:
    """Full /health: model availability, embedding and vector round trips, row count."""
    started = time.monotonic()
    try:
        response = await client.get(f"{config.STATS_REST_URL}/health", headers=_headers(), timeout=DEEP_TIMEOUT_S)
        body = response.json()
        checks = body.get("checks") or {}
        detail: dict[str, Any] = {
            "status": body.get("status"),
            "vector_row_count": body.get("vector_row_count"),
            "components": {
                name: {
                    "ok": bool(check.get("ok")),
                    **({"model": check["model"]} if "model" in check else {}),
                    **(
                        {"latency_ms": check["round_trip"].get("latency_ms")}
                        if isinstance(check.get("round_trip"), dict) else {}
                    ),
                }
                for name, check in checks.items()
                if isinstance(check, dict)
            },
        }
        ok = body.get("status") == "ok"
    except (httpx.HTTPError, ValueError) as exc:
        ok, detail = False, {"error": type(exc).__name__}
    sink.record_health_check("rest_deep", ok, (time.monotonic() - started) * 1000, detail)


async def _poll_forever() -> None:
    last_deep = 0.0
    async with httpx.AsyncClient() as client:
        while True:
            try:
                await asyncio.gather(probe_rest(client), probe_mcp(client))
                if time.monotonic() - last_deep >= config.STATS_DEEP_POLL_INTERVAL_S:
                    last_deep = time.monotonic()
                    await probe_rest_deep(client)
            except Exception as exc:  # keep polling no matter what
                log.warning("stats poller error: %s", exc)
            await asyncio.sleep(config.STATS_POLL_INTERVAL_S)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_poll_forever()) if config.STATS_POLL_INTERVAL_S > 0 else None
    log.info(
        "stats dashboard ready on %s:%d db=%s rest=%s mcp=%s",
        config.STATS_HOST, config.STATS_PORT, config.METRICS_DB_PATH, config.STATS_REST_URL, config.STATS_MCP_URL,
    )
    try:
        yield
    finally:
        if task:
            task.cancel()
        sink.flush()


app = FastAPI(title="context-engine stats", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/overview")
async def overview() -> dict[str, Any]:
    data = await asyncio.to_thread(collector.overview)
    data["poll"] = {
        "interval_s": config.STATS_POLL_INTERVAL_S,
        "deep_interval_s": config.STATS_DEEP_POLL_INTERVAL_S,
        "rest_url": config.STATS_REST_URL,
        "mcp_url": config.STATS_MCP_URL,
    }
    return data


@app.get("/api/series")
async def series(range: str = Query("7d")) -> dict[str, Any]:
    if range not in RANGES_S:
        raise HTTPException(status_code=400, detail=f"range must be one of {list(RANGES_S)}")
    return await asyncio.to_thread(collector.series, range)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.STATS_HOST, port=config.STATS_PORT, log_level="warning", access_log=False)
