"""
metrics_sink.py — durable, append-only metric samples for the stats dashboard.

The in-process RollingSeries in metrics.py resets on every restart. This sink
mirrors each sample into a local SQLite file so the dashboard on :9333 can chart
history. Writes are batched on a daemon thread and never raise into the request
path: if the database is unavailable, samples are dropped and logged once. The
dropped count is saved with the next successful write, for the dashboard.

Both the REST service and the MCP transport write here; WAL mode lets them and
the dashboard reader share the file.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from . import config
from .logger import log

FLUSH_INTERVAL_S = 2.0
MAX_QUEUE = 10_000
PRUNE_INTERVAL_S = 24 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    ts           REAL    NOT NULL,
    kind         TEXT    NOT NULL,
    key          TEXT    NOT NULL,
    duration_ms  REAL,
    outcome      TEXT,
    status_code  INTEGER,
    size_bytes   INTEGER
);
CREATE INDEX IF NOT EXISTS samples_kind_ts ON samples (kind, ts);
CREATE INDEX IF NOT EXISTS samples_ts ON samples (ts);

CREATE TABLE IF NOT EXISTS health_checks (
    ts           REAL    NOT NULL,
    target       TEXT    NOT NULL,
    ok           INTEGER NOT NULL,
    latency_ms   REAL,
    detail_json  TEXT
);
CREATE INDEX IF NOT EXISTS health_checks_target_ts ON health_checks (target, ts);

CREATE TABLE IF NOT EXISTS dropped_samples (
    ts           REAL    NOT NULL,
    count        INTEGER NOT NULL
);
"""


def connect(path: Path | None = None, *, readonly: bool = False) -> sqlite3.Connection:
    """Open the metrics database, creating the schema when writable."""
    db_path = Path(path or config.METRICS_DB_PATH)
    if readonly:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(SCHEMA)
    conn.row_factory = sqlite3.Row
    return conn


class MetricsSink:
    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, tuple]] = queue.Queue(maxsize=MAX_QUEUE)
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._enabled = config.METRICS_PERSIST
        self._failed = False
        self._dropped = 0
        self._last_prune = 0.0

    # ── public API ────────────────────────────────────────────────────────────
    def enable(self, enabled: bool) -> None:
        self._enabled = enabled

    def enqueue(
        self,
        kind: str,
        key: str,
        duration_ms: float | None,
        outcome: str,
        *,
        status_code: int | None = None,
        size_bytes: int | None = None,
    ) -> None:
        """Queue one metric sample. Never raises."""
        self._put("sample", (time.time(), kind, key, duration_ms, outcome, status_code, size_bytes))

    def record_health_check(
        self,
        target: str,
        ok: bool,
        latency_ms: float | None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Queue one health probe result. Never raises."""
        detail_json = json.dumps(detail, default=str, separators=(",", ":")) if detail else None
        self._put("health", (time.time(), target, 1 if ok else 0, latency_ms, detail_json))

    def flush(self) -> None:
        """Write all queued rows now (used by tests and shutdown)."""
        self._drain()

    # ── internals ─────────────────────────────────────────────────────────────
    def _put(self, table: str, row: tuple) -> None:
        if not self._enabled:
            return
        try:
            self._ensure_thread()
            self._queue.put_nowait((table, row))
        except queue.Full:
            self._dropped += 1
        except Exception as exc:  # pragma: no cover - defensive
            self._dropped += 1
            log.debug("metrics_sink enqueue failed: %s", exc)

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._start_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="metrics-sink", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            time.sleep(FLUSH_INTERVAL_S)
            self._drain()

    def _drain(self) -> None:
        samples: list[tuple] = []
        health: list[tuple] = []
        while True:
            try:
                table, row = self._queue.get_nowait()
            except queue.Empty:
                break
            (samples if table == "sample" else health).append(row)
        if not samples and not health:
            return
        unwritten = len(samples) + len(health)
        dropped = self._dropped
        try:
            conn = connect()
            try:
                with conn:
                    if samples:
                        conn.executemany(
                            "INSERT INTO samples (ts, kind, key, duration_ms, outcome, status_code, size_bytes) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            samples,
                        )
                    if health:
                        conn.executemany(
                            "INSERT INTO health_checks (ts, target, ok, latency_ms, detail_json) "
                            "VALUES (?, ?, ?, ?, ?)",
                            health,
                        )
                    if dropped:
                        conn.execute("INSERT INTO dropped_samples (ts, count) VALUES (?, ?)", (time.time(), dropped))
                unwritten = 0  # committed: a later prune error must not count these as dropped
                self._dropped -= dropped
                self._maybe_prune(conn)
            finally:
                conn.close()
            if self._failed:
                log.info("metrics_sink recovered db=%s", config.METRICS_DB_PATH)
                self._failed = False
        except Exception as exc:
            self._dropped += unwritten
            if not self._failed:
                log.warning("metrics_sink write failed db=%s: %s", config.METRICS_DB_PATH, exc)
                self._failed = True

    def _maybe_prune(self, conn: sqlite3.Connection) -> None:
        if config.METRICS_RETENTION_DAYS <= 0:
            return
        now = time.time()
        if now - self._last_prune < PRUNE_INTERVAL_S:
            return
        self._last_prune = now
        cutoff = now - config.METRICS_RETENTION_DAYS * 86400
        with conn:
            conn.execute("DELETE FROM samples WHERE ts < ?", (cutoff,))
            conn.execute("DELETE FROM health_checks WHERE ts < ?", (cutoff,))
            conn.execute("DELETE FROM dropped_samples WHERE ts < ?", (cutoff,))


sink = MetricsSink()
