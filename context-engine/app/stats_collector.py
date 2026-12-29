"""
stats_collector.py — read-side aggregation for the stats dashboard (:9333).

Two sources:
  * metrics.sqlite3 (metrics_sink.py) — one row per request (request_log.py),
    model and vector samples, and health checks.
  * the artifact store (events.jsonl + records/) — agent runs from before the
    request log existed. Values that were never recorded stay None; they are not
    estimated afterwards.

Everything here is read-only and safe to call repeatedly: the event log is
parsed incrementally and records are cached by (path, mtime). The HTTP server
only calls overview(), series() and recent_requests(), so another store can
replace SQLite behind those three.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import statistics
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .metrics import _percentile
from .metrics_sink import REQUEST_COLUMNS
from .tool_registry import ALL_TOOLS, DEFAULT_AGENT_TOOLS
from .request_log import TOOL_BY_PATH, agent_outcome, describe, label, request_repos

STUCK_RUN_AFTER_S = 3600
STUCK_RUN_FORGET_S = 7 * 86400   # a run that never ended is old news after a week
RANGES_S: dict[str, float | None] = {
    "24h": 86400,
    "7d": 7 * 86400,
    "30d": 30 * 86400,
    "90d": 90 * 86400,
    "all": None,
}
OUTCOMES = ("verified", "completed", "rejected", "incomplete", "failed")
CHARS_PER_TOKEN = 4   # rough average for English and code; used only for the savings estimate
COLD_LOAD_MS = 1000
REFRESH_TTL_S = 5        # views asked for together share one look at the files
SIZE_TTL_S = 300         # how long the total size of the saved files is reused
GROWTH_DAYS, GROWTH_MIN_DAYS = 14, 5   # days looked at for a growth forecast, and the fewest that allow one
OTHER_MODELS_WARN_BYTES = 2_000_000_000   # a second model this large rarely fits beside ours
DB_WARN_AT, DB_CRITICAL_AT, DB_WARN_DAYS = 0.8, 0.95, 30
AGENT_TOOL = "investigate_codebase"
SCRIPT_TOOLS = ("compare_names", "find_name")   # direct_answers.py
AGENT_MODEL_STEPS = ("Choose the next step", "Write the answer", "Check the answer")   # set in inference/service.py
# The first two were replaced by the batched operations; kept so history still charts.
INDEXING_OPS = (
    "supabase_upsert_chunk", "supabase_already_indexed",
    "supabase_upsert_batch", "supabase_path_hashes", "supabase_delete_stale", "supabase_search",
)
_AGENT_RECORD_TOOLS = {"agents/run": AGENT_TOOL, "agents/issue-auditor": "audit_issue"}


# ── shared artifact-store summaries (also served by REST /stats and /health) ──

def _records_dir(output_dir: Path | None = None) -> Path:
    return (output_dir or config.OUTPUT_DIR) / "records"


def artifact_summary(output_dir: Path | None = None) -> dict:
    root = output_dir or config.OUTPUT_DIR
    records_dir = _records_dir(root)
    markdown_dir = root / "markdown"
    summary = {
        "records": 0,
        "markdown": 0,
        "events_log_bytes": 0,
        "records_bytes": 0,
        "markdown_bytes": 0,
    }
    if records_dir.exists():
        for path in records_dir.glob("*.json"):
            summary["records"] += 1
            try:
                summary["records_bytes"] += path.stat().st_size
            except Exception:
                pass
    if markdown_dir.exists():
        for path in markdown_dir.glob("*.md"):
            summary["markdown"] += 1
            try:
                summary["markdown_bytes"] += path.stat().st_size
            except Exception:
                pass
    event_log = root / "events.jsonl"
    if event_log.exists():
        try:
            summary["events_log_bytes"] = event_log.stat().st_size
        except Exception:
            pass
    return summary


def context_note_summary(output_dir: Path | None = None) -> dict:
    total = 0
    by_repo: dict[str, int] = {}
    by_scope: dict[str, int] = {}
    by_source: dict[str, int] = {}
    warnings = 0
    records_dir = _records_dir(output_dir)
    if records_dir.exists():
        for path in records_dir.glob("context_note-*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                request = record.get("request") or {}
                response = record.get("response") or {}
                repo = str(request.get("repo") or "unknown")
                scope = str(request.get("scope") or "unknown")
                source = str(request.get("source") or "unknown")
                total += 1
                by_repo[repo] = by_repo.get(repo, 0) + 1
                by_scope[scope] = by_scope.get(scope, 0) + 1
                by_source[source] = by_source.get(source, 0) + 1
                warnings += len(response.get("warnings") or [])
            except Exception:
                continue
    return {
        "total": total,
        "by_repo": by_repo,
        "by_scope": by_scope,
        "by_source": by_source,
        "warning_count": warnings,
    }


# ── helpers ───────────────────────────────────────────────────────────────────

def parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None


def range_start(range_key: str, now: float | None = None) -> float | None:
    if range_key not in RANGES_S:
        raise ValueError(f"unknown range {range_key!r}; expected one of {sorted(RANGES_S)}")
    span = RANGES_S[range_key]
    return None if span is None else (now or time.time()) - span


def bucket_size_s(range_key: str) -> int:
    return 3600 if range_key == "24h" else 86400


def bucket_start(ts: float, size_s: int, offset_s: int = 0) -> int:
    """Start of the hour or day holding ts, for a viewer offset_s ahead of UTC."""
    return int((ts + offset_s) // size_s * size_s - offset_s)


def _bucket_keys(start: float, end: float, size_s: int, offset_s: int = 0) -> list[int]:
    first = bucket_start(start, size_s, offset_s)
    return list(range(first, bucket_start(end, size_s, offset_s) + size_s, size_s))


def _useful(row: dict[str, Any]) -> bool:
    return row.get("outcome") in {"verified", "completed"} and row.get("verdict") != "wrong"


def saved_tokens(row: dict[str, Any]) -> int | None:
    """Estimated tokens the calling agent did not have to read, for one request.

    (repository text read for the caller - text returned to it) / 4 characters.

    - An answer that was rejected, incomplete, failed or called wrong by its caller saved nothing: the caller
      still has the question, so what it was sent counts as a cost.
    - None means no saving is claimed: the tool did what the caller's own search
      would have done, the caller supplied the text (a diff), or the request is
      older than the request log.
    The text is counted once. An agent resends what it read on every step, so its
    real bill would usually be higher.
    """
    source, returned = row.get("source_chars"), row.get("returned_chars")
    if source is None or returned is None:
        return None
    return round(((source if _useful(row) else 0) - returned) / CHARS_PER_TOKEN)


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _median(values: list[float]) -> float | None:
    return _percentile(values, 0.50) if values else None


def _sum_known(rows: list[dict[str, Any]], key: str) -> int | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) if values else None


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def _file_bytes(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


# ── artifact store index (incremental) ────────────────────────────────────────

class ArtifactIndex:
    """Incremental view over events.jsonl and records/*.json."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir
        self._event_offset = 0
        self._event_inode: int | None = None
        self.first_seen: dict[str, dict[str, Any]] = {}
        self.last_seen: dict[str, dict[str, Any]] = {}
        self._records: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._refreshed = 0.0
        self._size: tuple[float, int] = (0.0, 0)

    @property
    def root(self) -> Path:
        return self.output_dir or config.OUTPUT_DIR

    def refresh(self) -> None:
        """Read what changed. The page asks for several views at once; they share one pass."""
        with self._lock:
            if self._refreshed and time.monotonic() - self._refreshed < REFRESH_TTL_S:
                return
            self._refresh_events()
            self._refresh_records()
            self._refreshed = time.monotonic()

    def total_bytes(self) -> int:
        """Size of everything saved. Looking at thousands of files is slow when memory is short."""
        with self._lock:
            measured, size = self._size
            if not measured or time.monotonic() - measured >= SIZE_TTL_S:
                size = _dir_bytes(self.root)
                self._size = (time.monotonic(), size)
            return size

    def _refresh_events(self) -> None:
        log_path = self.root / "events.jsonl"
        try:
            stat = log_path.stat()
        except OSError:
            return
        if self._event_inode != stat.st_ino or stat.st_size < self._event_offset:
            self._event_offset = 0
            self._event_inode = stat.st_ino
            self.first_seen.clear()
            self.last_seen.clear()
        with log_path.open("rb") as handle:
            handle.seek(self._event_offset)
            data = handle.read()
        last_newline = data.rfind(b"\n")
        if last_newline < 0:
            return
        self._event_offset += last_newline + 1
        for line in data[: last_newline + 1].splitlines():
            try:
                event = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            event_id = event.get("event_id")
            ts = parse_ts(event.get("timestamp"))
            if not event_id or ts is None:
                continue
            row = {"tool": str(event.get("tool") or "unknown"), "status": str(event.get("status") or ""), "ts": ts}
            self.first_seen.setdefault(event_id, row)
            self.last_seen[event_id] = row

    def _refresh_records(self) -> None:
        records_dir = _records_dir(self.root)
        if not records_dir.exists():
            return
        live: set[str] = set()
        for path in records_dir.glob("*.json"):
            key = str(path)
            live.add(key)
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            cached = self._records.get(key)
            if cached and cached[0] == mtime:
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            self._records[key] = (mtime, self._summarize_record(record, path))
        for stale in set(self._records) - live:
            self._records.pop(stale, None)

    @staticmethod
    def _summarize_record(record: dict[str, Any], path: Path) -> dict[str, Any]:
        request = record.get("request") if isinstance(record.get("request"), dict) else {}
        response = record.get("response") if isinstance(record.get("response"), dict) else {}
        repos = request_repos(request)
        return {
            "event_id": record.get("event_id") or path.stem,
            "tool": str(record.get("tool") or "unknown"),
            "status": str(record.get("status") or ""),
            "stopped_reason": response.get("stopped_reason"),
            "ts": parse_ts(record.get("timestamp")),
            "task": label(describe(request)),
            "repo": repos[0] if repos else None,
            "bytes": _file_bytes(path) or 0,
            # (tool, succeeded) for each call; a result in brackets is an error or an empty search.
            "calls": [
                (str(call.get("name")), not str(call.get("result", "")).startswith("["))
                for call in response.get("tool_calls_made") or [] if isinstance(call, dict)
            ],
            "memory_used": response.get("memory_context_used"),
        }

    def records(self) -> list[dict[str, Any]]:
        return [summary for _, summary in list(self._records.values())]


# ── collector ─────────────────────────────────────────────────────────────────

class StatsCollector:
    def __init__(self, *, db_path: Path | None = None, output_dir: Path | None = None) -> None:
        self.db_path = db_path
        self.index = ArtifactIndex(output_dir)

    # SQLite access ------------------------------------------------------------
    def _db(self) -> sqlite3.Connection | None:
        path = Path(self.db_path or config.METRICS_DB_PATH)
        if not path.exists():
            return None
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        except sqlite3.Error:
            return None
        conn.row_factory = sqlite3.Row
        return conn

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        conn = self._db()
        if conn is None:
            return []
        try:
            return conn.execute(sql, params).fetchall()
        except sqlite3.Error:
            return []
        finally:
            conn.close()

    def metrics_since(self) -> float | None:
        rows = self._query("SELECT MIN(ts) AS ts FROM samples")
        return rows[0]["ts"] if rows and rows[0]["ts"] is not None else None

    def metrics_dropped(self) -> int:
        rows = self._query("SELECT COALESCE(SUM(count), 0) AS n FROM dropped_samples")
        return rows[0]["n"] if rows else 0

    # Health -------------------------------------------------------------------
    def latest_health(self) -> dict[str, Any]:
        rows = self._query(
            "SELECT h.target, h.ts, h.ok, h.latency_ms, h.detail_json FROM health_checks h "
            "JOIN (SELECT target, MAX(ts) AS ts FROM health_checks GROUP BY target) m "
            "ON h.target = m.target AND h.ts = m.ts"
        )
        latest: dict[str, Any] = {}
        for row in rows:
            detail = json.loads(row["detail_json"]) if row["detail_json"] else None
            latest[row["target"]] = {
                "ok": bool(row["ok"]),
                "checked_at": row["ts"],
                "latency_ms": row["latency_ms"],
                "detail": detail,
            }
        return latest

    def uptime(self, start: float | None, targets: tuple[str, ...] = ("rest", "mcp")) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for target in targets:
            rows = self._query(
                "SELECT ts, ok FROM health_checks WHERE target = ? AND ts >= ? ORDER BY ts",
                (target, start or 0),
            )
            checks = len(rows)
            ok = sum(1 for row in rows if row["ok"])
            incidents: list[dict[str, Any]] = []
            open_incident: dict[str, Any] | None = None
            for row in rows:
                if not row["ok"] and open_incident is None:
                    open_incident = {"target": target, "started_at": row["ts"], "ended_at": None, "checks": 0}
                if not row["ok"] and open_incident is not None:
                    open_incident["checks"] += 1
                if row["ok"] and open_incident is not None:
                    open_incident["ended_at"] = row["ts"]
                    incidents.append(open_incident)
                    open_incident = None
            if open_incident is not None:
                incidents.append(open_incident)
            result[target] = {
                "checks": checks,
                "uptime_pct": round(100 * ok / checks, 2) if checks else None,
                "incidents": incidents,
            }
        return result

    # Requests -----------------------------------------------------------------
    def log_start(self) -> float | None:
        """When the request log began; older requests are rebuilt from saved records."""
        rows = self._query("SELECT MIN(ts) AS ts FROM requests")
        return rows[0]["ts"] if rows else None

    def requests(self, start: float | None, end: float) -> list[dict[str, Any]]:
        rows = [dict(row) for row in self._query(
            "SELECT * FROM requests WHERE ts >= ? AND ts <= ?", (start or 0, end))]
        log_start = self.log_start()
        rows += self._older_requests(start or 0, end if log_start is None else min(end, log_start))
        verdicts = {row["id"]: row for row in self._query("SELECT * FROM verdicts")}
        for row in rows:
            row["verdict"] = verdicts[row["id"]]["verdict"] if row["id"] in verdicts else None
            row["saved_tokens"] = saved_tokens(row)
        return sorted(rows, key=lambda row: row["ts"])

    def _older_requests(self, start: float, end: float) -> list[dict[str, Any]]:
        """Requests from before the log: agent runs from their records, other tools from timings."""
        blank = dict.fromkeys(REQUEST_COLUMNS)
        rows = []
        for record in self.index.records():
            tool = _AGENT_RECORD_TOOLS.get(record["tool"])
            if tool is None:
                continue
            first = self.index.first_seen.get(record["event_id"])
            last = self.index.last_seen.get(record["event_id"])
            ts = first["ts"] if first else record["ts"]
            outcome = agent_outcome(record["status"], record["stopped_reason"])
            if ts is None or not start <= ts < end or outcome == "running":
                continue
            by_script = any(name in SCRIPT_TOOLS for name, _ in record["calls"])
            rows.append({**blank, "id": record["event_id"], "ts": ts, "tool": tool, "task": record["task"],
                         "repo": record["repo"], "handled_by": "script" if by_script else "agent", "outcome": outcome,
                         "reason": record["stopped_reason"],
                         "duration_ms": (last["ts"] - ts) * 1000 if last and last["ts"] > ts else None})
        keys = {f"POST {path}": tool for path, tool in TOOL_BY_PATH.items()}
        for row in self._query(
            "SELECT rowid AS n, ts, key, duration_ms, status_code FROM samples WHERE kind = 'request' "
            f"AND key IN ({', '.join('?' * len(keys))}) AND ts >= ? AND ts < ?", (*keys, start, end),
        ):
            failed = (row["status_code"] or 200) >= 400
            rows.append({**blank, "id": f"sample-{row['n']}", "ts": row["ts"], "tool": keys[row["key"]],
                         "outcome": "failed" if failed else "completed",
                         "reason": f"HTTP {row['status_code']}" if failed else None,
                         "duration_ms": row["duration_ms"]})
        return rows

    def recent_requests(self, range_key: str, limit: int = 200, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        self.index.refresh()
        rows = self.requests(range_start(range_key, now), now)
        runs = {record["event_id"]: record for record in self.index.records()}
        for row in rows[-limit:]:
            row["steps_used"] = list(dict.fromkeys(step["name"] for step in self._steps(row, runs)))
        return {"total": len(rows), "requests": [
            {name: row.get(name) for name in (
                "id", "ts", "tool", "task", "repo", "client", "source", "handled_by", "outcome", "reason",
                "duration_ms", "queue_ms", "tokens_in", "tokens_out", "saved_tokens", "steps_used", "verdict")}
            for row in reversed(rows[-limit:])
        ]}

    @staticmethod
    def _steps(row: dict[str, Any], runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Recorded steps of a request; older agent runs only have their tool calls, without times."""
        if row.get("steps"):
            return [step for step in json.loads(row["steps"]) if step["kind"] != "note"]
        return [{"kind": "tool", "name": name, "ok": ok} for name, ok in runs.get(row["id"], {}).get("calls", [])]

    def agent_view(self, range_key: str, now: float | None = None) -> dict[str, Any]:
        """The engine as a tree, with what passed through each part, and the most common paths."""
        now = now or time.time()
        self.index.refresh()
        rows = self.requests(range_start(range_key, now), now)
        runs = {record["event_id"]: record for record in self.index.records()}
        used: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        requests_using: Counter = Counter()
        last_used: dict[tuple[str, str], float] = {}
        flows: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        tool_calls = []
        for row in rows:
            steps = self._steps(row, runs)
            for step in steps:
                name = step["name"].split(":")[0] if step["name"].startswith("Review part") else step["name"]
                if name.startswith("Review part"):
                    name = "Review one part"
                used[(step["kind"], name)].append(step)
                last_used[(step["kind"], name)] = row["ts"]
            requests_using.update({(step["kind"], step["name"]) for step in steps})
            tools = tuple(dict.fromkeys(step["name"] for step in steps if step["kind"] == "tool"))
            if row["handled_by"] == "agent":
                tool_calls.append(sum(step["kind"] == "tool" for step in steps))
            if row["source"] or row["handled_by"]:
                flows[(row["client"], row["source"], row["tool"], row["handled_by"], tools, row["outcome"])].append(row)

        def step_stats(kind: str, name: str) -> dict[str, Any]:
            steps = used.get((kind, name), [])
            timed = [step["ms"] for step in steps if step.get("ms") is not None]
            return {
                "kind": kind, "name": name, "calls": len(steps), "failures": sum(step.get("ok") is False for step in steps),
                "requests": requests_using[(kind, name)], "p50_ms": _median(timed),
                "p95_ms": _percentile(timed, 0.95) if timed else None, "timed": len(timed),
                "tokens_in": _sum_known(steps, "tokens_in"), "tokens_out": _sum_known(steps, "tokens_out"),
                "last_ts": last_used.get((kind, name)),
            }

        by_agent = [row for row in rows if row["handled_by"] == "agent"]
        memory = [runs[row["id"]]["memory_used"] for row in by_agent if row["id"] in runs]
        active = sum(
            last["status"] == "running" and now - last["ts"] < STUCK_RUN_AFTER_S for last in self.index.last_seen.values())
        deep = (self.latest_health().get("rest_deep") or {}).get("detail") or {}
        return {
            "sources": self._group([row for row in rows if row["source"]], "source"),
            "clients": [
                {**entry, "source": source}
                for source in ("mcp", "rest")
                for entry in self._group([row for row in rows if row["source"] == source], "client")
            ],
            "handlers": {
                name: {
                    **(self._group([row for row in rows if (row["handled_by"] or "older") == name], "handled_by") or [{}])[0],
                    "tools": self._group([row for row in rows if (row["handled_by"] or "older") == name], "tool"),
                } for name in ("script", "agent", "model", "search", "older")
            },
            "script_tools": [step_stats("tool", name) for name in SCRIPT_TOOLS],
            "agent_steps": [step_stats("model", name) for name in AGENT_MODEL_STEPS],
            "agent_tools": [
                {**step_stats("tool", name), "enabled": name in DEFAULT_AGENT_TOOLS} for name in ALL_TOOLS
            ],
            "harness": {
                "running": min(active, config.AGENT_RUN_CONCURRENCY),
                "waiting": max(0, active - config.AGENT_RUN_CONCURRENCY),
                "max_steps": config.AGENT_MAX_ITERATIONS,
                "max_repair_steps": config.AGENT_MAX_REPAIR_ITERATIONS,
                "time_limit_s": config.OLLAMA_AGENT_TIMEOUT,
                "context_tokens": deep.get("context_tokens"),
                "tool_calls_per_run": round(sum(tool_calls) / len(tool_calls), 1) if tool_calls else None,
                "memory_rate": _rate(sum(bool(value) for value in memory), len(memory)),
                "ran_out": sum(row["reason"] in {"max_iterations", "timeout"} for row in by_agent),
                "outcomes": Counter(row["outcome"] for row in by_agent),
            },
            "flows": [
                {"client": key[0], "source": key[1], "tool": key[2], "handled_by": key[3], "steps": list(key[4]),
                 "outcome": key[5], "requests": len(members),
                 "p50_ms": _median([row["duration_ms"] for row in members if row["duration_ms"] is not None])}
                for key, members in sorted(flows.items(), key=lambda item: -len(item[1]))[:12]
            ],
        }

    def trace(self, request_id: str) -> dict[str, Any] | None:
        """Everything saved about one request, or None when there is no such request."""
        self.index.refresh()
        logged = self._query("SELECT * FROM requests WHERE id = ?", (request_id,))
        record = self._run_record(request_id)
        if logged:
            row = dict(logged[0])
        else:
            older = (row for row in self._older_requests(0, time.time() + 1) if row["id"] == request_id)
            row = next(older, None)
            if row is None:
                return None
        said = self._query("SELECT verdict, note, client FROM verdicts WHERE id = ?", (request_id,))
        row["verdict"] = said[0]["verdict"] if said else None
        row["verdict_by"] = said[0]["client"] if said else None
        row["verdict_note"] = said[0]["note"] if said and config.METRICS_STORE_TASK_TEXT else None
        row["saved_tokens"] = saved_tokens(row)
        steps = json.loads(row.pop("steps", None) or "[]")
        artifact = row.pop("artifact", None)
        if not config.METRICS_STORE_TASK_TEXT:
            return {**row, "steps": [], "text_off": True}
        response = (record or {}).get("response") or {}
        verification = response.get("verification") or {}
        # Runs from before steps were recorded still have their tool calls, without timings.
        steps = steps or [
            {"kind": "tool", "name": call.get("name"), "ok": not str(call.get("result", "")).startswith("["),
             "input": json.dumps(call.get("arguments")), "output": call.get("result")}
            for call in response.get("tool_calls_made") or []
        ]
        question = ((record or {}).get("request") or {}).get("task")
        return {
            **row,
            "task": question or row.get("task"),
            "answer": response.get("final_answer") or self._report(artifact, row),
            "check": {
                "passed": verification.get("passed"),
                "reason": verification.get("rationale"),
                "unsupported": verification.get("unsupported_claims") or [],
            } if verification else None,
            "warnings": response.get("warnings") or [],
            "steps": steps,
        }

    def _run_record(self, request_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[\w-]{1,120}", request_id):
            return None
        try:
            return json.loads((_records_dir(self.index.root) / f"{request_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _report(self, name: str | None, row: dict[str, Any]) -> str | None:
        """The saved report of a request, unless a later request has replaced the file."""
        if not name or not re.fullmatch(r"[\w.-]+\.md", name):
            return None
        path = self.index.root / name
        try:
            replaced = path.stat().st_mtime > row["ts"] + (row["duration_ms"] or 0) / 1000 + 5
            return None if replaced else path.read_text(encoding="utf-8")[:50_000]
        except OSError:
            return None

    @staticmethod
    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        outcomes = Counter(row["outcome"] for row in rows)
        questions = [row for row in rows if row["tool"] == AGENT_TOOL]
        logged = [row for row in questions if row["handled_by"] and row["model_calls"] is not None]
        by_agent = [row for row in questions if row["handled_by"] == "agent"]
        measured = [row for row in rows if row["saved_tokens"] is not None]
        timed = [row["duration_ms"] for row in questions if row["duration_ms"] is not None]
        saved = sum(row["saved_tokens"] for row in measured) if measured else None
        price = config.STATS_INPUT_PRICE_PER_M
        return {
            "requests": len(rows),
            "outcomes": {name: outcomes.get(name, 0) for name in OUTCOMES},
            "failed_rate": _rate(outcomes.get("failed", 0), len(rows)),
            "saved_tokens": saved,
            "saved_usd": round(saved * price / 1e6, 2) if saved is not None and price > 0 else None,
            "saved_from": len(measured),
            "source_tokens": round(sum(row["source_chars"] for row in measured if _useful(row)) / CHARS_PER_TOKEN),
            "returned_tokens": round(sum(row["returned_chars"] for row in measured) / CHARS_PER_TOKEN),
            "tokens_in": _sum_known(rows, "tokens_in"),
            "tokens_out": _sum_known(rows, "tokens_out"),
            "questions": len(questions),
            "question_p50_ms": _median(timed),
            "question_p95_ms": _percentile(timed, 0.95) if timed else None,
            "agent_answers": len(by_agent),
            "verified_rate": _rate(sum(row["outcome"] == "verified" for row in by_agent), len(by_agent)),
            "script_rate": _rate(sum(row["handled_by"] == "script" for row in logged), len(logged)),
            "script_answers": sum(row["handled_by"] == "script" for row in logged),
            "logged_questions": len(logged),
            "closed": {name: sum(row["verdict"] == name for row in rows) for name in ("keep", "done", "wrong")},
            "verified_but_wrong": sum(row["verdict"] == "wrong" and row["outcome"] == "verified" for row in rows),
        }

    @staticmethod
    def _group(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
        """Count, speed, failures and savings per value of key, busiest first."""
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[row[key] or "unknown"].append(row)
        result = []
        for name, members in groups.items():
            durations = [row["duration_ms"] for row in members if row["duration_ms"] is not None]
            result.append({
                "name": name,
                "requests": len(members),
                "last_ts": max(row["ts"] for row in members),
                "problems": sum(row["outcome"] in {"rejected", "incomplete", "failed"} for row in members),
                "p50_ms": _median(durations),
                "p95_ms": _percentile(durations, 0.95) if durations else None,
                "queue_ms": _median([row["queue_ms"] for row in members if row["queue_ms"] is not None]),
                "saved_tokens": _sum_known(members, "saved_tokens"),
                "tokens_in": _sum_known(members, "tokens_in"),
                "tokens_out": _sum_known(members, "tokens_out"),
            })
        return sorted(result, key=lambda entry: -entry["requests"])

    @staticmethod
    def _trend(
        rows: list[dict[str, Any]], buckets: list[int], size_s: int, offset_s: int,
    ) -> list[dict[str, Any]]:
        members: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            members[bucket_start(row["ts"], size_s, offset_s)].append(row)
        trend = []
        for bucket in buckets:
            inside = members.get(bucket, [])
            outcomes = Counter(row["outcome"] for row in inside)
            timed = [row["duration_ms"] for row in inside if row["tool"] == AGENT_TOOL and row["duration_ms"] is not None]
            trend.append({
                "t": bucket,
                "outcomes": {name: outcomes.get(name, 0) for name in OUTCOMES},
                "answers": {
                    name: sum(row["outcome"] == name for row in inside if row["handled_by"] == "agent") for name in OUTCOMES
                },
                "saved_tokens": _sum_known(inside, "saved_tokens"),
                "tokens_in": _sum_known(inside, "tokens_in"),
                "tokens_out": _sum_known(inside, "tokens_out"),
                "p50_ms": _median(timed),
                "p95_ms": _percentile(timed, 0.95) if timed else None,
            })
        return trend

    # Models and indexing --------------------------------------------------------
    def models(self, start: float | None, end: float) -> list[dict[str, Any]]:
        groups: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in self._query(
            "SELECT * FROM samples WHERE kind = 'inference' AND key NOT LIKE 'embed%' AND ts >= ? AND ts <= ?",
            (start or 0, end),
        ):
            groups[row["key"].split(":", 2)[-1]].append(row)
        result = []
        for model, rows in groups.items():
            durations = [row["duration_ms"] for row in rows]
            # Databases from before the token columns have no such keys until a service adds them.
            counted = [dict(row) for row in rows if "tokens_out" in row.keys() and row["tokens_out"] is not None]
            writing_ms = sum(row["output_ms"] or 0 for row in counted)
            result.append({
                "model": model,
                "calls": len(rows),
                "timeouts": sum(row["outcome"] == "timeout" for row in rows),
                "errors": sum(row["outcome"] not in {"success", "timeout"} for row in rows),
                "p50_ms": _median(durations),
                "p95_ms": _percentile(durations, 0.95),
                "tokens_in": _sum_known(counted, "tokens_in"),
                "tokens_out": _sum_known(counted, "tokens_out"),
                "tokens_per_s": round(sum(row["tokens_out"] for row in counted if row["output_ms"]) / writing_ms * 1000, 1)
                if writing_ms else None,
                "cold_loads": sum((row["load_ms"] or 0) > COLD_LOAD_MS for row in counted) if counted else None,
            })
        return sorted(result, key=lambda entry: -entry["calls"])

    def indexing(self, start: float | None, end: float) -> list[dict[str, Any]]:
        groups: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in self._query(
            "SELECT key, duration_ms, outcome FROM samples WHERE ts >= ? AND ts <= ? AND ("
            f"(kind = 'vector' AND key IN ({', '.join('?' * len(INDEXING_OPS))})) "
            "OR (kind = 'inference' AND key LIKE 'embed%'))", (start or 0, end, *INDEXING_OPS),
        ):
            groups[row["key"].split(":", 1)[0]].append(row)
        return [{
            "key": key,
            "calls": len(rows),
            "p50_ms": _median([row["duration_ms"] for row in rows]),
            "p95_ms": _percentile([row["duration_ms"] for row in rows], 0.95),
            "failures": sum(row["outcome"] != "success" for row in rows),
        } for key, rows in sorted(groups.items(), key=lambda item: -len(item[1]))]

    def database(self) -> dict[str, Any] | None:
        """How full the Supabase database is, how fast it grows, and what purging would free."""
        detail = (self.latest_health().get("rest_deep") or {}).get("detail") or {}
        stats = detail.get("database")
        if not stats:
            return None
        used = stats.get("database_bytes")
        limit = config.SUPABASE_DB_LIMIT_MB * 1024 * 1024
        growth = self._daily_growth()
        purge: list[dict[str, Any]] = []
        kept = None
        # Deleting rows leaves their space inside the table for new ones. A table that was
        # just purged looks as if its rows were huge, so the leaner table sets the size of a row.
        sizes = [
            (table, (table.get("data_bytes") or 0) + (table.get("index_bytes") or 0))
            for table in (stats["code"], stats["archive"]) if table.get("rows")
        ]
        per_row = min((size / table["rows"] for table, size in sizes if size), default=0)
        reusable = round(sum(size - per_row * table["rows"] for table, size in sizes if table is stats["archive"] and size))
        for table, size in sizes:
            if not size:
                continue
            if table.get("throwaway"):
                purge = [{**entry, "bytes": round(per_row * entry["rows"])} for entry in table["throwaway"]]
                kept = table["rows"] - sum(entry["rows"] for entry in purge)
                older = sum(entry["older"]["30"] for entry in purge)
                old_bytes = round(per_row * older)
        return {
            "used_bytes": used,
            "limit_bytes": round(limit) or None,
            "used_rate": _rate(used, limit) if used is not None and limit else None,
            "growth_bytes_per_day": round(growth) if growth is not None else None,
            "reusable_bytes": reusable,
            "days_left": round(max(0, limit - used + reusable) / growth) if used is not None and limit and growth else None,
            "throwaway": purge,
            "throwaway_old_rows": older if purge else None,
            "throwaway_old_bytes": old_bytes if purge else None,
            "kept_rows": kept,
        }

    def _daily_growth(self) -> float | None:
        """What the database gains on a typical day, or None until there are enough days to tell.

        The middle value of the daily changes: indexing a large project once, or a purge,
        moves one day a lot and says nothing about the days to come.
        """
        checked = self._query("SELECT MAX(ts) AS ts FROM health_checks WHERE target = 'rest_deep'")
        if not checked or checked[0]["ts"] is None:
            return None
        sizes = [row["bytes"] for row in self.database_sizes(checked[0]["ts"] - GROWTH_DAYS * 86400, 86400)]
        changes = [after - before for before, after in zip(sizes, sizes[1:])]
        return max(0.0, statistics.median(changes)) if len(changes) >= GROWTH_MIN_DAYS else None

    def database_sizes(self, start: float | None, size_s: int, offset_s: int = 0) -> list[dict[str, Any]]:
        """Last known size of the whole database in each period."""
        latest: dict[int, int] = {}
        for row in self._query(
            "SELECT ts, json_extract(detail_json, '$.database.database_bytes') AS n FROM health_checks "
            "WHERE target = 'rest_deep' AND ts >= ? ORDER BY ts", (start or 0,),
        ):
            if isinstance(row["n"], int):
                latest[bucket_start(row["ts"], size_s, offset_s)] = row["n"]
        return [{"t": bucket, "bytes": size} for bucket, size in latest.items()]

    def vector_rows(self, start: float | None, size_s: int, offset_s: int = 0) -> list[dict[str, Any]]:
        """Last known row count of the vector table in each period."""
        latest: dict[int, int] = {}
        for row in self._query(
            "SELECT ts, json_extract(detail_json, '$.vector_row_count') AS n FROM health_checks "
            "WHERE target = 'rest_deep' AND ts >= ? ORDER BY ts", (start or 0,),
        ):
            if isinstance(row["n"], int):
                latest[bucket_start(row["ts"], size_s, offset_s)] = row["n"]
        return [{"t": bucket, "rows": count} for bucket, count in latest.items()]

    def stuck_runs(self, now: float) -> list[dict[str, Any]]:
        stuck = []
        for event_id, last in list(self.index.last_seen.items()):
            if last["status"] == "running" and STUCK_RUN_AFTER_S < now - last["ts"] < STUCK_RUN_FORGET_S:
                stuck.append({"event_id": event_id, "tool": last["tool"], "started_at": last["ts"]})
        return sorted(stuck, key=lambda row: row["started_at"], reverse=True)

    def storage(self, now: float) -> dict[str, Any]:
        root = self.index.root
        summary = artifact_summary(root)
        total_bytes = self.index.total_bytes()
        growth: Counter = Counter()
        cutoff = now - 30 * 86400
        for record in self.index.records():
            ts = record.get("ts")
            if ts is not None and ts >= cutoff:
                growth[bucket_start(ts, 86400)] += record.get("bytes", 0)
        try:
            disk = shutil.disk_usage(root if root.exists() else Path.home())
            disk_info = {"total_bytes": disk.total, "free_bytes": disk.free, "used_bytes": disk.used}
        except OSError:
            disk_info = {}
        db_path = Path(self.db_path or config.METRICS_DB_PATH)
        db_bytes = sum(
            size for suffix in ("", "-wal", "-shm")
            if (size := _file_bytes(Path(f"{db_path}{suffix}"))) is not None
        )
        logs = {
            name: _file_bytes(config.STATS_LOG_DIR / name)
            for name in ("context-manager.log", "context-engine-mcp.log", "context-engine-stats.log")
        }
        return {
            "artifacts_total_bytes": total_bytes,
            "artifacts_max_mb": config.ARTIFACTS_MAX_MB,
            **summary,
            "record_bytes_per_day_30d": round(sum(growth.values()) / 30),
            "disk": disk_info,
            "metrics_db_bytes": db_bytes,
            "metrics_since": self.metrics_since(),
            "metrics_dropped": self.metrics_dropped(),
            "log_bytes": logs,
        }

    # Public snapshots -----------------------------------------------------------
    def overview(self, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        self.index.refresh()
        return {
            "generated_at": now,
            "health": self.latest_health(),
            "stuck_runs": self.stuck_runs(now),
            "storage": self.storage(now),
        }

    def series(self, range_key: str, now: float | None = None, offset_s: int = 0) -> dict[str, Any]:
        """Everything for one period. offset_s is the viewer's distance from UTC, so days are their days."""
        now = now or time.time()
        start = range_start(range_key, now)
        size_s = bucket_size_s(range_key)
        self.index.refresh()
        rows = self.requests(start, now)
        uptime = self.uptime(start)
        summary = self.summarize(rows)
        previous = self._previous(start, now)
        first = start if start is not None else min((row["ts"] for row in rows), default=now)
        return {
            "generated_at": now,
            "range": range_key,
            "bucket_s": size_s,
            "log_start": self.log_start(),
            "summary": summary,
            "previous": previous,
            "trend": self._trend(rows, _bucket_keys(first, now, size_s, offset_s), size_s, offset_s),
            "tools": self._group(rows, "tool"),
            "repos": self._group(rows, "repo"),
            "clients": self._group([row for row in rows if row["source"]], "client"),
            "stop_reasons": Counter(
                row["reason"] or "unknown" for row in rows
                if row["handled_by"] == "agent" and row["outcome"] not in {"verified", "completed"}
            ).most_common(),
            "models": self.models(start, now),
            "indexing": self.indexing(start, now),
            "vector_rows": self.vector_rows(start, size_s, offset_s),
            "database": self.database(),
            "database_sizes": self.database_sizes(start, size_s, offset_s),
            "uptime": uptime,
            "attention": self.attention(summary, previous, uptime, now),
        }

    def _previous(self, start: float | None, now: float) -> dict[str, Any] | None:
        """The period of equal length before this one, or None when it is not fully recorded."""
        if start is None:
            return None
        before = start - (now - start)
        rows = self.requests(before, start)
        first_event = min((row["ts"] for row in self.index.first_seen.values()), default=None)
        if not rows or first_event is None or first_event > before:
            return None
        summary = self.summarize(rows)
        log_start = self.log_start()
        if log_start is None or log_start > before:
            for key in ("saved_tokens", "saved_usd", "tokens_in", "tokens_out", "script_rate"):
                summary[key] = None
        return summary

    def attention(
        self, summary: dict[str, Any], previous: dict[str, Any] | None, uptime: dict[str, Any], now: float,
    ) -> list[dict[str, str]]:
        """What a person should look at, most serious first. Empty means nothing stands out."""
        items: list[dict[str, str]] = []

        def add(level: str, title: str, detail: str, tab: str) -> None:
            items.append({"level": level, "title": title, "detail": detail, "tab": tab})

        names = {"rest": "The REST service", "mcp": "The MCP service"}
        health = self.latest_health()
        for target, name in names.items():
            if target in health and not health[target]["ok"]:
                add("critical", f"{name} is down", "The last check failed.", "system")
        deep = health.get("rest_deep")
        if deep and not deep["ok"] and health.get("rest", {}).get("ok"):
            broken = [part for part, check in ((deep["detail"] or {}).get("components") or {}).items() if not check["ok"]]
            add("critical", "A dependency is failing", ", ".join(broken) or "The full health check failed.", "system")
        others = ((deep or {}).get("detail") or {}).get("other_models") or {}
        if sum(others.values()) >= OTHER_MODELS_WARN_BYTES:
            add("warning", "Another model is using this Mac's memory",
                ", ".join(f"{name} ({size / 1e9:.1f} GB)" for name, size in others.items())
                + ". Requests here get slow or time out while it runs.", "system")
        for run in self.stuck_runs(now)[:3]:
            hours = (now - run["started_at"]) / 3600
            add("warning", "An agent run never finished", f"{run['event_id']}, started {hours:.0f} hours ago.", "requests")
        rate, answers = summary["verified_rate"], summary["agent_answers"]
        if rate is not None and answers >= 5 and rate < 0.6:
            add("warning", f"Only {rate:.0%} of agent answers passed the check",
                f"{answers} answers in this period. Narrower questions usually do better.", "quality")
        if (summary["failed_rate"] or 0) >= 0.05 and summary["outcomes"]["failed"] >= 3:
            add("warning", f"{summary['outcomes']['failed']} requests failed",
                f"{summary['failed_rate']:.0%} of all requests in this period.", "requests")
        if previous and summary["questions"] >= 5 and previous["questions"] >= 5:
            now_ms, before_ms = summary["question_p50_ms"], previous["question_p50_ms"]
            if now_ms and before_ms and now_ms > 1.5 * before_ms:
                add("warning", "Answers are slower than before",
                    f"Typical answer {now_ms / 1000:.0f} s, was {before_ms / 1000:.0f} s.", "speed")
        if wrong := summary["verified_but_wrong"]:
            add("warning", f"The check passed {wrong} answer{'s' if wrong > 1 else ''} that turned out wrong",
                "Reported by the agents that asked.", "quality")
        for target, name in names.items():
            outages = len(uptime[target]["incidents"])
            if outages >= 3:
                add("warning", f"{name} went down {outages} times", "Restarts count too.", "system")
        database = self.database() or {}
        full = database.get("used_rate")
        if full is not None and full >= DB_WARN_AT:
            add("critical" if full >= DB_CRITICAL_AT else "warning", f"The database is {full:.0%} full",
                "Purge old agent runs or raise the plan limit.", "system")
        elif (database.get("days_left") or DB_WARN_DAYS) < DB_WARN_DAYS:
            add("warning", f"The database fills up in about {database['days_left']} days",
                "At the rate of a typical day in the last two weeks.", "system")
        limit = config.ARTIFACTS_MAX_MB * 1024 * 1024
        used = self.index.total_bytes()
        if limit and used > 1.1 * limit:
            add("warning", "Saved results are over their size limit",
                f"{used / 1048576:.0f} MB of {config.ARTIFACTS_MAX_MB} MB.", "system")
        if dropped := self.metrics_dropped():
            add("warning", f"{dropped} metric samples were lost", "The metrics database could not be written.", "system")
        return sorted(items, key=lambda item: item["level"] != "critical")
