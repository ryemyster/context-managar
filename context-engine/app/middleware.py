"""
middleware.py — API key auth and request ID tracing middleware.
"""

import json
import time
import traceback
import uuid
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from . import config, request_log
from .logger import log, request_id_var
from .metrics import metrics

_BYPASS_PATHS = {"/health", "/healthcheck", "/setup"}
# Probes and polls say nothing about real use, and there are thousands a day.
_MONITORING_PATHS = {"/health", "/healthcheck", "/stats", "/debug", "/favicon.ico"}


def _is_monitoring(request: Request) -> bool:
    path = request.url.path
    return path in _MONITORING_PATHS or (request.method == "GET" and "/status/" in path)


async def _start_request_log(request: Request, rid: str) -> request_log.RequestLog | None:
    """Begin the request's row when it asks for work. Agent runs log themselves when they end."""
    tool = request_log.TOOL_BY_PATH.get(request.url.path) if request.method == "POST" else None
    if tool is None:
        return None
    try:
        body = json.loads(await request.body())
    except ValueError:
        body = None
    repos = request_log.request_repos(body)
    return request_log.start(request_log.RequestLog(
        id=f"req-{rid}-{uuid.uuid4().hex[:6]}",
        tool=tool,
        task=request_log.describe(body),
        repo=repos[0] if repos else None,
        **caller(request),
    ))


def caller(request: Request) -> dict[str, str | None]:
    """Who sent the request; the MCP adapter names itself and its client."""
    client = request.headers.get("X-Context-Client", "")[:40]
    return {"source": "mcp" if request.headers.get("X-Context-Source") == "mcp" else "rest", "client": client or None}


def _metric_path(request: Request) -> str:
    """
    Route template for metric keys (`/agents/run/status/{run_id}`), so each run
    id does not become its own endpoint series. Falls back to the raw path for
    unmatched requests (404s).
    """
    route = request.scope.get("route")
    return getattr(route, "path", None) or request.url.path


class AuthMiddleware(BaseHTTPMiddleware):
    """
    API key enforcement. Enabled only when CONTEXT_ENGINE_API_KEY is set.
    Skips auth for health/setup paths so monitoring works unauthenticated.
    Local dev: leave the env var unset — all requests pass through.
    Cloud: set CONTEXT_ENGINE_API_KEY to a strong secret.
    """
    async def dispatch(self, request: Request, call_next):
        if config.CONTEXT_ENGINE_API_KEY:
            if request.url.path not in _BYPASS_PATHS:
                key = request.headers.get("X-API-Key", "")
                if key != config.CONTEXT_ENGINE_API_KEY:
                    log.warning("auth rejected path=%s", request.url.path)
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "X-API-Key required"},
                        headers={"WWW-Authenticate": "ApiKey"},
                    )
        return await call_next(request)


class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        t0 = time.monotonic()
        request_log.set_monitoring(_is_monitoring(request))
        entry = await _start_request_log(request, rid)
        try:
            response = await call_next(request)
        except Exception:
            if entry:
                entry.finish("failed", "server error")
            dur = time.monotonic() - t0
            log.error("unhandled path=%s dur=%.3fs\n%s",
                      request.url.path, dur, traceback.format_exc())
            return JSONResponse(status_code=500, content={"detail": "internal server error"})
        finally:
            request_id_var.reset(token)
        dur = time.monotonic() - t0
        ms  = dur * 1000
        if entry:
            size = response.headers.get("content-length")
            entry.returned_chars = int(size) if size and size.isdigit() else None
            all_model_calls_failed = entry.model_calls > 0 and entry.model_failures == entry.model_calls
            if response.status_code >= 400:
                entry.finish("failed", f"HTTP {response.status_code}")
            elif all_model_calls_failed:
                entry.finish("failed", "model error or timeout")
            else:
                entry.finish("completed")
        metrics.record_request(request.method, _metric_path(request), response.status_code, ms)
        slow = ms > config.SLOW_REQUEST_MS
        lvl = log.warning if (response.status_code >= 500 or slow) else log.info
        extra = " SLOW" if slow else ""
        lvl("%s %s %d %.0fms%s rid=%s", request.method, request.url.path, response.status_code, ms, extra, rid)
        response.headers["X-Request-Id"] = rid
        return response
