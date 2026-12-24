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
    size_bytes   INTEGER,
    tokens_in    INTEGER,
    tokens_out   INTEGER,
    output_ms    REAL,
    load_ms      REAL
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

CREATE TABLE IF NOT EXISTS requests (
    id             TEXT PRIMARY KEY,
    ts             REAL NOT NULL,
    tool           TEXT NOT NULL,
    task           TEXT,
    repo           TEXT,
    source         TEXT,
    client         TEXT,
    handled_by     TEXT,
    outcome        TEXT,
    reason         TEXT,
    duration_ms    REAL,
    queue_ms       REAL,
    model_ms       REAL,
    model_calls    INTEGER,
    tokens_in      INTEGER,
    tokens_out     INTEGER,
    source_chars   INTEGER,
    returned_chars INTEGER,
    artifact       TEXT,
    steps          TEXT
);
CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);

CREATE TABLE IF NOT EXISTS verdicts (
    id             TEXT PRIMARY KEY,
    ts             REAL NOT NULL,
    verdict        TEXT NOT NULL,
    note           TEXT,
    client         TEXT
);

CREATE TABLE IF NOT EXISTS dropped_samples (
    ts           REAL    NOT NULL,
    count        INTEGER NOT NULL
);
"""


# Columns added after the first release; an existing database gets them on connect.
ADDED_COLUMNS = {
    "samples": {"tokens_in": "INTEGER", "tokens_out": "INTEGER", "output_ms": "REAL", "load_ms": "REAL"},
    "requests": {"artifact": "TEXT", "steps": "TEXT"},
}

REQUEST_COLUMNS = (
    "id", "ts", "tool", "task", "repo", "source", "client", "handled_by", "outcome", "reason", "duration_ms",
    "queue_ms", "model_ms", "model_calls", "tokens_in", "tokens_out", "source_chars", "returned_chars",
    "artifact", "steps",
)

_INSERTS = {
    "sample": (
        "INSERT INTO samples (ts, kind, key, duration_ms, outcome, status_code, size_bytes, "
        "tokens_in, tokens_out, output_ms, load_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    ),
    "health": "INSERT INTO health_checks (ts, target, ok, latency_ms, detail_json) VALUES (?, ?, ?, ?, ?)",
    "verdict": "INSERT OR REPLACE INTO verdicts (id, ts, verdict, note, client) VALUES (?, ?, ?, ?, ?)",
    "request": (
        f"INSERT OR REPLACE INTO requests ({', '.join(REQUEST_COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(REQUEST_COLUMNS))})"
    ),
}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, columns in ADDED_COLUMNS.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, kind in columns.items():
            if name in present:
                continue
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc):   # another service just added it
                    raise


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
        _add_missing_columns(conn)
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
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        output_ms: float | None = None,
        load_ms: float | None = None,
    ) -> None:
        """Queue one metric sample. Never raises."""
        self._put("sample", (time.time(), kind, key, duration_ms, outcome, status_code, size_bytes,
                             tokens_in, tokens_out, output_ms, load_ms))

    def record_request(self, row: dict[str, Any]) -> None:
        """Queue one finished request (see request_log.py). Never raises."""
        self._put("request", tuple(row.get(name) for name in REQUEST_COLUMNS))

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

    def record_verdict(self, run_id: str, verdict: str, note: str | None, client: str | None) -> None:
        """Queue what a caller said about an answer. Never raises."""
        self._put("verdict", (run_id, time.time(), verdict, note, client))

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
        rows: dict[str, list[tuple]] = {}
        while True:
            try:
                table, row = self._queue.get_nowait()
            except queue.Empty:
                break
            rows.setdefault(table, []).append(row)
        if not rows:
            return
        unwritten = sum(len(batch) for batch in rows.values())
        dropped = self._dropped
        try:
            conn = connect()
            try:
                with conn:
                    for table, batch in rows.items():
                        conn.executemany(_INSERTS[table], batch)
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
            conn.execute("DELETE FROM requests WHERE ts < ?", (cutoff,))
            conn.execute("DELETE FROM verdicts WHERE ts < ?", (cutoff,))
            conn.execute("DELETE FROM dropped_samples WHERE ts < ?", (cutoff,))


sink = MetricsSink()
