"""
request_log.py — one row per request: what was asked, who answered it, what it cost.

The middleware (or the agent background worker) starts a RequestLog; code further
down adds what it knows through current(): model tokens, waiting time, and how much
source text was read for the caller. finish() saves the row through metrics_sink.

Token savings are not stored. The row holds the measured parts, and
stats_collector.saved_tokens() is the one place that turns them into an estimate.
"""

from __future__ import annotations

import json
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from . import config
from .metrics_sink import sink

# REST path -> the MCP tool name for the same work, so a request reads the same
# however it arrived. Paths not listed (status polls, health, /index) are not requests.
TOOL_BY_PATH = {
    "/context": "load_context",
    "/dependencies": "dependency_analysis",
    "/diff-summary": "review_diff",
    "/draft": "draft_file",
    "/find": "find_in_code",
    "/read": "read_file",
    "/routes": "route_analysis",
    "/scaffold": "scaffold_files",
    "/scan": "scan_directory",
    "/store-context-note": "store_context_note",
    "/notes": "manage_notes",
    "/summarize": "summarize_file",
    "/vector-search": "vector_search",
}

LABEL_CHARS = 200
MAX_STEPS = 100
DETAIL_CHARS = 600

_current: ContextVar[RequestLog | None] = ContextVar("request_log", default=None)
# True while serving a health probe or a status poll, whose samples are not saved.
_monitoring: ContextVar[bool] = ContextVar("monitoring", default=False)


@dataclass
class RequestLog:
    id: str
    tool: str
    task: str = ""
    repo: str | None = None
    source: str = "rest"
    client: str | None = None
    handled_by: str | None = None      # "script", "agent", "model" or "search"
    source_chars: int | None = None    # text read for the caller; None = no saving is claimed
    returned_chars: int | None = None
    queue_ms: float = 0.0
    model_ms: float = 0.0
    model_calls: int = 0
    model_failures: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_known: bool = True
    artifact: str | None = None        # file name of the saved report
    step: str = "Model call"           # what the next model call is for
    steps: list[dict[str, Any]] = field(default_factory=list)
    ts: float = field(default_factory=time.time)
    started: float = field(default_factory=time.monotonic)

    def add_model_call(self, duration_ms: float, ok: bool, tokens_in: int | None, tokens_out: int | None) -> None:
        self.model_calls += 1
        self.model_ms += duration_ms
        self.model_failures += not ok
        if tokens_in is None or tokens_out is None:
            self.tokens_known = False
        else:
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
        self._add_step("model", self.step, duration_ms, ok=ok, tokens_in=tokens_in, tokens_out=tokens_out)

    def add_tool_call(self, name: str, arguments: dict, result: str, duration_ms: float, ok: bool) -> None:
        self._add_step("tool", name, duration_ms, ok=ok, input=json.dumps(arguments, default=str)[:DETAIL_CHARS],
                       output=result[:DETAIL_CHARS])

    def add_note(self, name: str, text: str = "") -> None:
        """Something that happened between steps, such as a rejected answer."""
        self._add_step("note", name, 0.0, output=text[:DETAIL_CHARS])

    def _add_step(self, kind: str, name: str, duration_ms: float, **details: Any) -> None:
        if len(self.steps) < MAX_STEPS:
            at_ms = (time.monotonic() - self.started) * 1000 - duration_ms
            self.steps.append({"kind": kind, "name": name, "at_ms": round(max(0.0, at_ms)), "ms": round(duration_ms), **details})

    def finish(self, outcome: str, reason: str | None = None) -> None:
        """Save the row. Never raises."""
        sink.record_request({
            "id": self.id,
            "ts": self.ts,
            "tool": self.tool,
            "task": label(self.task) if config.METRICS_STORE_TASK_TEXT else None,
            "repo": self.repo,
            "source": self.source,
            "client": self.client,
            "handled_by": self.handled_by or ("model" if self.model_calls else "search"),
            "outcome": outcome,
            "reason": reason,
            "duration_ms": (time.monotonic() - self.started) * 1000,
            "queue_ms": self.queue_ms,
            "model_ms": self.model_ms,
            "model_calls": self.model_calls,
            # A total that misses a call would read as a real one, so it stays unknown.
            "tokens_in": self.tokens_in if self.tokens_known else None,
            "tokens_out": self.tokens_out if self.tokens_known else None,
            "source_chars": self.source_chars,
            "returned_chars": self.returned_chars,
            "artifact": self.artifact,
            # Steps quote questions and code, so they follow the same setting as the question.
            "steps": json.dumps(self.steps) if self.steps and config.METRICS_STORE_TASK_TEXT else None,
        })


def start(entry: RequestLog) -> RequestLog:
    _current.set(entry)
    return entry


def current() -> RequestLog | None:
    return _current.get()


def is_monitoring() -> bool:
    return _monitoring.get()


def set_monitoring(value: bool) -> None:
    _monitoring.set(value)


def add_source(chars: int) -> None:
    """Count text that was read so the caller did not have to read it."""
    entry = current()
    if entry:
        entry.source_chars = (entry.source_chars or 0) + chars


def set_step(name: str) -> None:
    """Name the model calls that follow, for the request's trace."""
    entry = current()
    if entry:
        entry.step = name


def add_note(name: str, text: str = "") -> None:
    entry = current()
    if entry:
        entry.add_note(name, text)


def label(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= LABEL_CHARS else text[:LABEL_CHARS - 1].rstrip() + "…"


def agent_outcome(status: str | None, stopped_reason: str | None) -> str:
    """The outcome shown for an agent run, from its saved status and stop reason."""
    if status == "running":
        return "running"
    if status == "verified":
        return "verified"
    if stopped_reason == "verification_failed":
        return "rejected"
    if status in {"complete", "insufficient_evidence"}:
        return "completed"
    if status in {"partial", "blocked", "max_iterations"}:
        return "incomplete"
    return "failed"


def describe(body: Any) -> str:
    """A short label for a request body."""
    if not isinstance(body, dict):
        return ""
    if isinstance(body.get("diff"), str):
        files = re.findall(r"(?m)^diff --git a/.* b/(.+)$", body["diff"])
        more = f" and {len(files) - 1} more" if len(files) > 1 else ""
        return f"Diff of {files[0]}{more}" if files else "Diff"
    for key in ("task", "query", "title", "file", "path"):
        if isinstance(body.get(key), str) and body[key].strip():
            return body[key]
    return ""


def repo_prefix(path: Any) -> str | None:
    """owner/repo of a request path, or None. Accepts absolute paths under REPO_ROOT."""
    if not isinstance(path, str):
        return None
    root = str(config.REPO_ROOT)
    path = path.strip()
    if path == root or path.startswith(root + "/"):
        path = path[len(root):]
    elif path.startswith("/"):
        return None
    parts = [part for part in path.split("/") if part]
    if len(parts) < 2 or parts[0] in {".", "..", "~"}:
        return None
    return f"{parts[0]}/{parts[1]}"


def request_repos(body: Any) -> list[str]:
    """Repositories a request names, in its paths first and then in its text."""
    if not isinstance(body, dict):
        return []
    repos: list[str | None] = [repo_prefix(body.get(key)) for key in ("repo", "path", "file")]
    for key in ("paths", "required_paths", "context_files"):
        values = body.get(key)
        if isinstance(values, list):
            repos.extend(repo_prefix(value) for value in values)
    task = body.get("task")
    if not any(repos) and isinstance(task, str):
        # "and/or" looks like a path too, so text only counts when the folder exists.
        for match in re.findall(r"(?<![\w./-])[\w.-]+/[\w.-]+", task):
            name = match.rstrip(".")
            if ".." not in name and (config.REPO_ROOT / name).is_dir():
                repos.append(name)
    return list(dict.fromkeys(repo for repo in repos if repo))
