#!/usr/bin/env python3
"""
stats_server.py — local stats dashboard for context-engine (127.0.0.1:9333).

A separate process from the REST service on purpose: a dashboard hosted by the
service it monitors cannot report that service being down. It polls REST and MCP
health, persists the results through metrics_sink, and serves an HTML page plus
two JSON endpoints built by stats_collector.

    GET /                              dashboard page
    GET /static/...                    its script and styles
    GET /api/overview                  current health, stuck runs, storage
    GET /api/series?range=7d           totals, trends, speed, quality, uptime
    GET /api/requests?range=7d         the most recent requests
    GET /api/agent?range=7d            the engine as a tree: callers, handlers, tools, flows
    GET /api/notes                     every curated note, without its full text
    GET /api/notes/{id}                one note with its text
    GET /api/requests/{id}             one request: question, answer, check, steps

Local by default: it listens on this machine and only answers to a local host
name. To serve it anywhere else, STATS_PASSWORD is required (HTTP Basic, any user
name) and TLS has to come from whatever is in front of it.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(__file__))
from app import config, notes
from app.logger import log
from app.metrics_sink import sink
from app.stats_collector import RANGES_S, StatsCollector

STATIC_DIR = Path(__file__).parent / "app" / "static" / "stats"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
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
            "database": body.get("database"),
            "indexed_projects": body.get("indexed_projects") or {},
            "context_tokens": body.get("loaded_context") or body.get("num_ctx"),
            "other_models": body.get("other_loaded_models") or {},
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
    warm_up = asyncio.create_task(asyncio.to_thread(collector.index.refresh))   # the first read takes seconds
    log.info(
        "stats dashboard ready on %s:%d db=%s rest=%s mcp=%s",
        config.STATS_HOST, config.STATS_PORT, config.METRICS_DB_PATH, config.STATS_REST_URL, config.STATS_MCP_URL,
    )
    try:
        yield
    finally:
        await warm_up
        if task:
            task.cancel()
        sink.flush()


app = FastAPI(title="context-engine stats", lifespan=lifespan, docs_url=None, redoc_url=None)


def _password_ok(header: str) -> bool:
    scheme, _, encoded = header.partition(" ")
    if scheme.lower() != "basic":
        return False
    try:
        password = base64.b64decode(encoded, validate=True).partition(b":")[2]
    except (binascii.Error, ValueError):
        return False
    return secrets.compare_digest(password, config.STATS_PASSWORD.encode())


def _refusal(request: Request) -> PlainTextResponse | None:
    if config.STATS_PASSWORD:
        if not _password_ok(request.headers.get("authorization", "")):
            return PlainTextResponse("Password required", 401, {"WWW-Authenticate": 'Basic realm="Context Engine"'})
    elif request.url.hostname not in LOCAL_HOSTS:
        # Without a password, a web page elsewhere could point its own name at
        # this machine and read the dashboard through the visitor's browser.
        return PlainTextResponse("Unknown host", 403)
    return None


@app.middleware("http")
async def guard(request: Request, call_next):
    response = _refusal(request) or await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/overview")
async def overview() -> dict[str, Any]:
    data = await asyncio.to_thread(collector.overview)
    data["poll"] = {
        "interval_s": config.STATS_POLL_INTERVAL_S,
        "deep_interval_s": config.STATS_DEEP_POLL_INTERVAL_S,
    }
    return data


def _check_range(value: str) -> str:
    if value not in RANGES_S:
        raise HTTPException(status_code=400, detail=f"range must be one of {list(RANGES_S)}")
    return value


@app.get("/api/series")
async def series(range: str = Query("7d"), utc_offset_min: int = Query(0, ge=-840, le=840)) -> dict[str, Any]:
    return await asyncio.to_thread(collector.series, _check_range(range), offset_s=utc_offset_min * 60)


@app.get("/api/requests")
async def recent_requests(range: str = Query("7d"), limit: int = Query(200, ge=1, le=1000)) -> dict[str, Any]:
    return await asyncio.to_thread(collector.recent_requests, _check_range(range), limit)


@app.get("/api/notes")
async def saved_notes() -> dict[str, Any]:
    return await asyncio.to_thread(notes.list_notes, "", "", "", "", 1000)


@app.get("/api/notes/{note_id}")
async def saved_note(note_id: str) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(notes.open_note, note_id)
    except notes.NoteError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/agent")
async def agent(range: str = Query("7d")) -> dict[str, Any]:
    return await asyncio.to_thread(collector.agent_view, _check_range(range))


@app.get("/api/requests/{request_id}")
async def request_trace(request_id: str) -> dict[str, Any]:
    found = await asyncio.to_thread(collector.trace, request_id)
    if found is None:
        raise HTTPException(status_code=404, detail="no such request")
    return found


def startup_problem() -> str | None:
    if config.STATS_HOST not in LOCAL_HOSTS and not config.STATS_PASSWORD:
        return f"STATS_HOST={config.STATS_HOST} serves other machines; set STATS_PASSWORD first."
    return None


if __name__ == "__main__":
    import uvicorn

    if problem := startup_problem():
        sys.exit(problem)
    uvicorn.run(app, host=config.STATS_HOST, port=config.STATS_PORT, log_level="warning", access_log=False)
