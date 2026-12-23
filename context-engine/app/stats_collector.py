"""
stats_collector.py — read-side aggregation for the stats dashboard (:9333).

Two sources:
  * metrics.sqlite3 (metrics_sink.py) — latency samples and health checks,
    persisted from the moment metric persistence shipped.
  * the artifact store (events.jsonl + records/) — usage, agent-run outcomes,
    and impact, available back to the first recorded event.

Everything here is read-only and safe to call repeatedly: the event log is
parsed incrementally and records are cached by (path, mtime).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config
from .metrics import _percentile

STUCK_RUN_AFTER_S = 3600
RANGES_S: dict[str, float | None] = {
    "24h": 86400,
    "7d": 7 * 86400,
    "30d": 30 * 86400,
    "90d": 90 * 86400,
    "all": None,
}
OUTCOME_ORDER = ["verified", "unverified", "partial", "failed", "running"]
LATENCY_KINDS = ("request", "mcp_tool", "inference", "vector", "agent_run")
# The first two were replaced by the batched operations; kept so history still charts.
SYNC_VECTOR_OPS = (
    "supabase_upsert_chunk", "supabase_already_indexed",
    "supabase_upsert_batch", "supabase_path_hashes", "supabase_delete_stale", "supabase_search",
)
# Health polling (including this dashboard's own poller) would otherwise
# dominate the REST latency trend and the slow-request count.
MONITORING_REQUEST_KEYS = frozenset({"GET /healthcheck", "GET /health", "GET /stats", "GET /debug"})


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


def bucket_start(ts: float, size_s: int) -> int:
    return int(ts // size_s * size_s)


def _bucket_keys(start: float, end: float, size_s: int) -> list[int]:
    first = bucket_start(start, size_s)
    return list(range(first, bucket_start(end, size_s) + size_s, size_s))


def _repo_prefix(path: Any) -> str | None:
    if not isinstance(path, str):
        return None
    parts = [p for p in path.strip().strip("/").split("/") if p]
    if len(parts) < 2 or parts[0] in {".", ".."}:
        return None
    return f"{parts[0]}/{parts[1]}"


def _request_repos(request: dict[str, Any]) -> set[str]:
    repos: set[str] = set()
    for key in ("repo", "path", "file"):
        if (repo := _repo_prefix(request.get(key))):
            repos.add(repo)
    for key in ("paths", "required_paths", "context_files"):
        values = request.get(key)
        if isinstance(values, list):
            for value in values:
                if (repo := _repo_prefix(value)):
                    repos.add(repo)
    return repos


def _latency_summary(values: list[float], outcomes: Iterable[str]) -> dict[str, Any]:
    counts = Counter(outcomes)
    total = len(values)
    errors = total - counts.get("success", 0)
    return {
        "count": total,
        "error_count": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "timeout_count": counts.get("timeout", 0),
        "p50_ms": _percentile(values, 0.50),
        "p95_ms": _percentile(values, 0.95),
        "p99_ms": _percentile(values, 0.99),
        "max_ms": round(max(values), 2) if values else 0.0,
    }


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

    @property
    def root(self) -> Path:
        return self.output_dir or config.OUTPUT_DIR

    def refresh(self) -> None:
        self._refresh_events()
        self._refresh_records()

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
        tool = str(record.get("tool") or "unknown")
        summary: dict[str, Any] = {
            "event_id": record.get("event_id") or path.stem,
            "tool": tool,
            "status": str(record.get("status") or ""),
            "ts": parse_ts(record.get("timestamp")),
            "repos": sorted(_request_repos(request)),
            "bytes": _file_bytes(path) or 0,
        }
        if tool in {"agents/run", "agents/issue-auditor"}:
            verification = response.get("verification") if isinstance(response.get("verification"), dict) else {}
            coverage = response.get("evidence_coverage") if isinstance(response.get("evidence_coverage"), dict) else {}
            summary.update({
                "work_status": response.get("status"),
                "stopped_reason": response.get("stopped_reason"),
                "verification_passed": verification.get("passed"),
                "evidence_complete": coverage.get("complete"),
                "memory_used": bool(response.get("memory_context_used")),
                "iterations": response.get("iterations"),
            })
        if tool.startswith("mcp/"):
            # MCP writes a record only when it returns a summary reference
            # instead of the full payload, so this is payload kept out of the
            # caller's context window.
            summary["offloaded_bytes"] = len(json.dumps(response, sort_keys=True, default=str))
        if tool == "context_note":
            summary["note_repo"] = str(request.get("repo") or "unknown")
        return summary

    def records(self) -> list[dict[str, Any]]:
        return [summary for _, summary in self._records.values()]


def classify_run(summary: dict[str, Any]) -> str:
    if summary.get("verification_passed") is True:
        return "verified"
    status = str(summary.get("work_status") or summary.get("status") or "")
    if status == "verified":
        return "verified"
    if status == "running":
        return "running"
    if status in {"partial", "max_iterations", "blocked"}:
        return "partial"
    if status == "complete":
        return "unverified"
    return "failed"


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

    # Latency ------------------------------------------------------------------
    def latency(self, start: float | None, end: float, size_s: int) -> dict[str, Any]:
        rows = self._query(
            "SELECT ts, kind, key, duration_ms, outcome FROM samples "
            "WHERE ts >= ? AND duration_ms IS NOT NULL ORDER BY ts",
            (start or 0,),
        )
        by_key: dict[tuple[str, str], tuple[list[float], list[str]]] = defaultdict(lambda: ([], []))
        trend: dict[str, dict[int, list[float]]] = {"mcp_tool": defaultdict(list), "request": defaultdict(list)}
        slow = 0
        for row in rows:
            values, outcomes = by_key[(row["kind"], row["key"])]
            values.append(row["duration_ms"])
            outcomes.append(row["outcome"] or "")
            if row["kind"] == "request" and row["key"] in MONITORING_REQUEST_KEYS:
                continue
            if row["kind"] in trend:
                trend[row["kind"]][bucket_start(row["ts"], size_s)].append(row["duration_ms"])
            if row["kind"] == "request" and row["duration_ms"] > config.SLOW_REQUEST_MS:
                slow += 1

        series: dict[str, list[dict[str, Any]]] = {kind: [] for kind in LATENCY_KINDS}
        for (kind, key), (values, outcomes) in by_key.items():
            if kind in series:
                monitoring = kind == "request" and key in MONITORING_REQUEST_KEYS
                series[kind].append({"key": key, "monitoring": monitoring, **_latency_summary(values, outcomes)})
        for entries in series.values():
            entries.sort(key=lambda entry: (entry["monitoring"], -entry["count"]))

        first = rows[0]["ts"] if rows else end
        buckets = _bucket_keys(start if start is not None else first, end, size_s)
        trend_out = {
            kind: [
                {
                    "t": bucket,
                    "p50_ms": _percentile(points.get(bucket, []), 0.50) if points.get(bucket) else None,
                    "p95_ms": _percentile(points.get(bucket, []), 0.95) if points.get(bucket) else None,
                    "count": len(points.get(bucket, [])),
                }
                for bucket in buckets
            ]
            for kind, points in trend.items()
        }
        return {"series": series, "trend": trend_out, "slow_request_count": slow, "slow_request_ms": config.SLOW_REQUEST_MS}

    # Artifact-derived ---------------------------------------------------------
    def _runs(self) -> list[dict[str, Any]]:
        return [r for r in self.index.records() if r["tool"] in {"agents/run", "agents/issue-auditor"}]

    def run_durations(self, start: float | None, end: float, size_s: int) -> dict[str, Any]:
        per_bucket: dict[int, list[float]] = defaultdict(list)
        all_values: list[float] = []
        for event_id, first in self.index.first_seen.items():
            last = self.index.last_seen.get(event_id)
            if not last or first["tool"] != "agents/run" or first["status"] != "running":
                continue
            if last["status"] == "running" or last["ts"] < first["ts"]:
                continue
            if start is not None and first["ts"] < start:
                continue
            duration_ms = (last["ts"] - first["ts"]) * 1000
            per_bucket[bucket_start(first["ts"], size_s)].append(duration_ms)
            all_values.append(duration_ms)
        buckets = _bucket_keys(start if start is not None else min(per_bucket or [end]), end, size_s)
        return {
            "summary": _latency_summary(all_values, ["success"] * len(all_values)),
            "trend": [
                {
                    "t": bucket,
                    "p50_ms": _percentile(per_bucket[bucket], 0.50) if per_bucket.get(bucket) else None,
                    "p95_ms": _percentile(per_bucket[bucket], 0.95) if per_bucket.get(bucket) else None,
                    "count": len(per_bucket.get(bucket, [])),
                }
                for bucket in buckets
            ],
        }

    def usage(self, start: float | None, end: float, size_s: int) -> dict[str, Any]:
        per_bucket: dict[int, Counter] = defaultdict(Counter)
        totals: Counter = Counter()
        hours: Counter = Counter()
        first_ts = end
        for row in self.index.first_seen.values():
            if start is not None and row["ts"] < start:
                continue
            first_ts = min(first_ts, row["ts"])
            per_bucket[bucket_start(row["ts"], size_s)][row["tool"]] += 1
            totals[row["tool"]] += 1
            hours[datetime.fromtimestamp(row["ts"]).hour] += 1
        repos: Counter = Counter()
        for record in self.index.records():
            ts = record.get("ts")
            if ts is None or (start is not None and ts < start):
                continue
            for repo in record["repos"]:
                repos[repo] += 1
        buckets = _bucket_keys(start if start is not None else first_ts, end, size_s)
        return {
            "total_calls": sum(totals.values()),
            "by_tool": dict(totals.most_common()),
            "series": [{"t": bucket, "counts": dict(per_bucket.get(bucket, {}))} for bucket in buckets],
            "by_hour_local": [hours.get(hour, 0) for hour in range(24)],
            "top_repos": [{"repo": repo, "count": count} for repo, count in repos.most_common(10)],
        }

    def impact(self, start: float | None, end: float, size_s: int) -> dict[str, Any]:
        runs = [r for r in self._runs() if r.get("ts") is not None and (start is None or r["ts"] >= start)]
        outcome_counts: Counter = Counter()
        per_bucket: dict[int, Counter] = defaultdict(Counter)
        verified = attempted = evidence_complete = evidence_known = memory_used = 0
        for run in runs:
            outcome = classify_run(run)
            outcome_counts[outcome] += 1
            per_bucket[bucket_start(run["ts"], size_s)][outcome] += 1
            if run.get("tool") != "agents/run":
                continue
            if run.get("verification_passed") is not None:
                attempted += 1
                verified += 1 if run["verification_passed"] is True else 0
            if run.get("evidence_complete") is not None:
                evidence_known += 1
                evidence_complete += 1 if run["evidence_complete"] else 0
            memory_used += 1 if run.get("memory_used") else 0
        agent_runs = sum(1 for run in runs if run.get("tool") == "agents/run")

        offloaded = 0
        notes_by_repo: Counter = Counter()
        notes = 0
        for record in self.index.records():
            ts = record.get("ts")
            if ts is None or (start is not None and ts < start):
                continue
            offloaded += record.get("offloaded_bytes", 0)
            if record["tool"] == "context_note":
                notes += 1
                notes_by_repo[record.get("note_repo", "unknown")] += 1

        first_ts = min((run["ts"] for run in runs), default=end)
        buckets = _bucket_keys(start if start is not None else first_ts, end, size_s)
        return {
            "runs_total": len(runs),
            "outcomes": {key: outcome_counts.get(key, 0) for key in OUTCOME_ORDER},
            "outcome_series": [
                {"t": bucket, "counts": {key: per_bucket.get(bucket, Counter()).get(key, 0) for key in OUTCOME_ORDER}}
                for bucket in buckets
            ],
            "verification": {
                "attempted": attempted,
                "passed": verified,
                "pass_rate": round(verified / attempted, 4) if attempted else None,
                "unavailable": agent_runs - attempted,
            },
            "evidence_complete_rate": round(evidence_complete / evidence_known, 4) if evidence_known else None,
            "memory_use_rate": round(memory_used / agent_runs, 4) if agent_runs else None,
            "context_notes": {"total": notes, "by_repo": dict(notes_by_repo.most_common())},
            "offloaded_bytes": offloaded,
            "offloaded_tokens_est": offloaded // 4,
        }

    def stuck_runs(self, now: float) -> list[dict[str, Any]]:
        stuck = []
        for event_id, last in self.index.last_seen.items():
            if last["status"] == "running" and now - last["ts"] > STUCK_RUN_AFTER_S:
                stuck.append({"event_id": event_id, "tool": last["tool"], "started_at": last["ts"]})
        return sorted(stuck, key=lambda row: row["started_at"], reverse=True)

    def storage(self, now: float) -> dict[str, Any]:
        root = self.index.root
        summary = artifact_summary(root)
        total_bytes = _dir_bytes(root)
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
            "artifacts_dir": str(root),
            "artifacts_total_bytes": total_bytes,
            "artifacts_max_mb": config.ARTIFACTS_MAX_MB,
            **summary,
            "record_bytes_per_day_30d": round(sum(growth.values()) / 30),
            "disk": disk_info,
            "metrics_db_path": str(db_path),
            "metrics_db_bytes": db_bytes,
            "metrics_since": self.metrics_since(),
            "metrics_dropped": self.metrics_dropped(),
            "log_bytes": logs,
        }

    def sync(self, start: float | None, latency: dict[str, Any]) -> dict[str, Any]:
        vector = {entry["key"]: entry for entry in latency["series"]["vector"]}
        embed = [entry for entry in latency["series"]["inference"] if entry["key"].startswith(("embed:", "embed_batch:"))]
        rows = self._query(
            "SELECT ts, detail_json FROM health_checks WHERE target = 'rest_deep' AND ts >= ? ORDER BY ts",
            (start or 0,),
        )
        vector_rows = []
        for row in rows:
            try:
                count = (json.loads(row["detail_json"] or "{}") or {}).get("vector_row_count")
            except ValueError:
                count = None
            if isinstance(count, int):
                vector_rows.append({"t": row["ts"], "rows": count})
        return {
            "indexing": [vector[op] for op in SYNC_VECTOR_OPS if op in vector],
            "embedding": embed,
            "vector_rows": vector_rows,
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

    def series(self, range_key: str, now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        start = range_start(range_key, now)
        size_s = bucket_size_s(range_key)
        self.index.refresh()
        latency = self.latency(start, now, size_s)
        return {
            "generated_at": now,
            "range": range_key,
            "bucket_s": size_s,
            "start": start,
            "metrics_since": self.metrics_since(),
            "uptime": self.uptime(start),
            "latency": latency,
            "agent_run_duration": self.run_durations(start, now, size_s),
            "sync": self.sync(start, latency),
            "usage": self.usage(start, now, size_s),
            "impact": self.impact(start, now, size_s),
        }
