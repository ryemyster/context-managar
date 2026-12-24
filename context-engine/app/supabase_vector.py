"""
supabase_vector.py — Supabase pgvector integration.

Uses the Supabase REST API (PostgREST) via httpx.
No supabase-py dependency — keeps the image lean.

ALL operations degrade gracefully:
- If Supabase is not configured → return empty/None
- If table doesn't exist → return empty/None
- If network is unreachable → return empty/None

The calling code must never crash because vector ops failed.
"""

import asyncio
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import httpx
from . import config
from .archive_policy import NOT_KEPT, THROWAWAY, path_filter
from .logger import log
from .metrics import metrics
from .inference import inference
from .utils import chunk_text

_client: httpx.AsyncClient | None = None
_vector_ready = False                # stays True once a check has succeeded
_vector_checked_at: float | None = None
_check_lock = asyncio.Lock()
_RECHECK_AFTER_S = 60.0              # how long a failed check is trusted
_BATCH_SIZE = 32                     # chunks per embedding call and per upsert
_RETIRE_BATCH = 50                   # rows with their vectors, moved per request


def _headers() -> dict[str, str]:
    return {
        "apikey":        config.SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {config.SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type":  "application/json",
        "Prefer":        "return=minimal",
    }


def get_client() -> httpx.AsyncClient | None:
    global _client
    if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_ROLE_KEY:
        return None
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            base_url=config.SUPABASE_URL,
            timeout=15.0,
        )
    return _client


async def is_available() -> bool:
    """
    Check if Supabase is reachable and the vector table exists.

    Success is cached for the life of the process. A failure is retried after
    _RECHECK_AFTER_S, so a network blip at startup does not turn vectors off
    until the next restart. Callers that arrive during a check wait for its
    result instead of being told the database is down.
    """
    if _vector_ready:
        return True
    async with _check_lock:
        return await _check_available()


async def _check_available() -> bool:
    global _vector_ready, _vector_checked_at
    if _vector_ready:
        return True
    client = get_client()
    if client is None:
        return False
    started = time.monotonic()
    if _vector_checked_at is not None and started - _vector_checked_at < _RECHECK_AFTER_S:
        return False
    _vector_checked_at = started
    outcome = "error"
    try:
        # Query table with limit 0 just to check it exists
        r = await client.get(
            f"/rest/v1/{config.SUPABASE_VECTOR_TABLE}",
            params={"limit": "0"},
            headers=_headers(),
        )
        _vector_ready = r.status_code in (200, 206)
        outcome = "success" if _vector_ready else f"http_{r.status_code}"
        log.debug("supabase vector check status=%d ready=%s", r.status_code, _vector_ready)
    except Exception as e:
        log.warning("supabase vector check failed: %s", e)
    metrics.record_vector(
        operation="supabase_is_available",
        duration_ms=(time.monotonic() - started) * 1000,
        outcome=outcome,
    )
    return _vector_ready


async def is_supabase_reachable() -> bool:
    """Lightweight check — just hits the health endpoint."""
    client = get_client()
    if client is None:
        return False
    try:
        started = time.monotonic()
        r = await client.get("/rest/v1/", headers=_headers(), timeout=3.0)
        metrics.record_vector(
            operation="supabase_reachable",
            duration_ms=(time.monotonic() - started) * 1000,
            outcome="success" if r.status_code < 500 else f"http_{r.status_code}",
        )
        return r.status_code < 500
    except Exception:
        metrics.record_vector(
            operation="supabase_reachable",
            duration_ms=(time.monotonic() - started) * 1000 if 'started' in locals() else 0,
            outcome="error",
        )
        return False


def chunk_hash(path: str, chunk: str) -> str:
    return hashlib.sha256(f"{path}:{chunk}".encode()).hexdigest()[:32]


async def _table_request(
    operation: str, method: str, table: str, *, prefer: str = "return=minimal", **kwargs
):
    """One PostgREST call on a vector table. Returns the response, or None on failure."""
    client = get_client()
    if client is None:
        return None
    started = time.monotonic()
    outcome = "error"
    try:
        r = await client.request(
            method,
            f"/rest/v1/{table}",
            headers={**_headers(), "Prefer": prefer},
            **kwargs,
        )
        outcome = "success" if r.is_success else f"http_{r.status_code}"
        if not r.is_success:
            log.warning("supabase %s failed status=%d body=%s", operation, r.status_code, r.text[:200])
            return None
        return r
    except Exception as e:
        log.warning("supabase %s failed: %s", operation, e)
        return None
    finally:
        metrics.record_vector(
            operation=operation,
            duration_ms=(time.monotonic() - started) * 1000,
            outcome=outcome,
        )


async def _indexed_rows(path: str, table: str) -> dict[str, str] | None:
    """{chunk_hash: row id} already stored for path, or None when the lookup failed."""
    r = await _table_request(
        "supabase_path_hashes", "GET", table,
        params={"path": f"eq.{path}", "select": "id,chunk_hash"},
    )
    return {row["chunk_hash"]: row["id"] for row in r.json()} if r is not None else None


async def _upsert_rows(rows: list[dict], table: str) -> bool:
    # on_conflict names the unique column. Without it PostgREST merges on the
    # primary key, which these rows do not carry, and a repeat is a 409.
    r = await _table_request(
        "supabase_upsert_batch", "POST", table,
        prefer="resolution=merge-duplicates,return=minimal",
        params={"on_conflict": "chunk_hash"},
        json=rows,
    )
    return r is not None


async def _delete_rows(ids: list[str], table: str) -> bool:
    r = await _table_request(
        "supabase_delete_stale", "DELETE", table,
        params={"id": f"in.({','.join(map(str, ids))})"},
    )
    return r is not None


async def stored_rows(prefix: str) -> dict[str, dict[str, str]] | None:
    """{path: {chunk_hash: row id}} in the search table under prefix ("" = everything).

    None when any page could not be read: a partial list would look like missing rows.
    """
    stored: dict[str, dict[str, str]] = {}
    last = None
    while True:
        params = {"select": "id,path,chunk_hash", "order": "id", "limit": str(_PAGE)}
        if prefix:
            params["path"] = f"like.{prefix}*"
        if last:
            params["id"] = f"gt.{last}"
        r = await _table_request("supabase_path_hashes", "GET", config.SUPABASE_VECTOR_TABLE, params=params)
        if r is None:
            return None
        rows = r.json()
        for row in rows:
            # LIKE reads "_" as a wildcard, and the prefix also matches sibling names.
            if not prefix or row["path"] == prefix or row["path"].startswith(prefix + "/"):
                stored.setdefault(row["path"], {})[row["chunk_hash"]] = row["id"]
        if len(rows) < _PAGE:
            return stored
        last = rows[-1]["id"]


async def retire_rows(ids: list[str]) -> bool:
    """Move rows from the search table to the archive. Nothing is deleted unless its copy was saved."""
    for start in range(0, len(ids), _RETIRE_BATCH):
        batch = ids[start:start + _RETIRE_BATCH]
        found = await _table_request(
            "supabase_retire", "GET", config.SUPABASE_VECTOR_TABLE,
            params={"id": f"in.({','.join(batch)})", "select": "path,chunk,chunk_hash,embedding,metadata,created_at"},
        )
        if found is None:
            return False
        rows = found.json()
        if rows and await _table_request(
            "supabase_retire", "POST", config.SUPABASE_ARCHIVE_TABLE,
            prefer="resolution=ignore-duplicates,return=minimal", params={"on_conflict": "chunk_hash"}, json=rows,
        ) is None:
            return False
        if not await _delete_rows(batch, config.SUPABASE_VECTOR_TABLE):
            return False
    return True


async def index_chunks(
    path: str,
    chunks: list[str],
    *,
    table: str | None = None,
    embed_label: str | None = None,
    force: bool = False,
    prune: bool = False,
) -> tuple[int, int, int]:
    """
    Embed and store the chunks of one path, in the code table unless another
    table is named. Returns (indexed, skipped, errors).

    One lookup finds what is already stored, then new chunks are embedded and
    upserted in batches. force re-embeds stored chunks too. prune removes rows
    for this path whose text is no longer among the chunks; it runs only when
    every batch succeeded.
    """
    # Keyed by hash: one upsert cannot touch the same row twice.
    wanted = {chunk_hash(path, chunk): chunk for chunk in chunks if chunk.strip()}
    if not wanted:
        return 0, 0, 0
    table = table or config.SUPABASE_VECTOR_TABLE
    stored = await _indexed_rows(path, table)
    if stored is None:
        return 0, 0, len(wanted)  # store unreachable; embedding would be wasted
    pending = [(h, chunk) for h, chunk in wanted.items() if force or h not in stored]
    skipped = len(wanted) - len(pending)
    indexed = errors = 0
    label = embed_label or path

    for start in range(0, len(pending), _BATCH_SIZE):
        batch = pending[start:start + _BATCH_SIZE]
        vectors = await inference.embed_batch([f"{label}\n{chunk}" for _, chunk in batch])
        stored_ok = vectors is not None and await _upsert_rows([
            {"path": path, "chunk": chunk, "chunk_hash": h, "embedding": vector}
            for (h, chunk), vector in zip(batch, vectors)
        ], table)
        if stored_ok:
            indexed += len(batch)
        else:
            errors += len(batch)

    if prune and not errors:
        stale = [row_id for h, row_id in stored.items() if h not in wanted]
        for start in range(0, len(stale), 100):
            await _delete_rows(stale[start:start + 100], table)
        if stale:
            log.info("vector index pruned path=%s stale_chunks=%d", path, len(stale))
    return indexed, skipped, errors


async def search(
    query_embedding: list[float],
    limit: int = 8,
    threshold: float = 0.3,
    function: str | None = None,
) -> list[dict[str, Any]]:
    """
    Run vector similarity search via Supabase RPC (code and notes by default).
    Returns list of {path, chunk, similarity} dicts.
    Returns empty list on any failure.
    """
    client = get_client()
    if client is None:
        return []

    log.debug("supabase vector search limit=%d threshold=%.2f", limit, threshold)
    try:
        started = time.monotonic()
        r = await client.post(
            f"/rest/v1/rpc/{function or config.SUPABASE_MATCH_FUNCTION}",
            json={
                "query_embedding": query_embedding,
                "match_count":     limit,
                "match_threshold": threshold,
            },
            headers={**_headers(), "Prefer": ""},
        )
        if r.status_code == 200:
            results = r.json() or []
            metrics.record_vector(
                operation="supabase_search",
                duration_ms=(time.monotonic() - started) * 1000,
                outcome="success",
            )
            log.debug("supabase vector search done hits=%d", len(results))
            return results
        metrics.record_vector(
            operation="supabase_search",
            duration_ms=(time.monotonic() - started) * 1000,
            outcome=f"http_{r.status_code}",
        )
    except Exception as e:
        metrics.record_vector(
            operation="supabase_search",
            duration_ms=(time.monotonic() - started) * 1000 if 'started' in locals() else 0,
            outcome="error",
        )
        log.warning("supabase vector search failed: %s", e)
    return []


async def search_memory(
    query_embedding: list[float],
    limit: int = 5,
    threshold: float = 0.3,
) -> list[dict[str, Any]]:
    """Best matches across code, curated notes, and the archive of past runs."""
    current, past = await asyncio.gather(
        search(query_embedding, limit, threshold),
        search(query_embedding, limit, threshold, config.SUPABASE_ARCHIVE_MATCH_FUNCTION),
    )
    return sorted(current + past, key=lambda row: row["similarity"], reverse=True)[:limit]


# These counts take several requests each, so they are reused for an hour.
_COUNTS_TTL_S = 3600.0
PURGE_AGES = (30, 90)                # days; the ages the dashboard counts
_throwaway: tuple[float, list[dict[str, Any]]] | None = None
_PAGE = 1000                         # PostgREST returns at most this many rows
_projects: tuple[float, list[dict[str, Any]]] | None = None


def _total(response: httpx.Response) -> int | None:
    """Row count from a Content-Range header such as "0-0/5457"."""
    total = response.headers.get("content-range", "").rpartition("/")[2]
    return int(total) if total.isdigit() else None


async def _table_stats(client: httpx.AsyncClient, table: str) -> dict[str, Any]:
    response = await client.get(
        f"/rest/v1/{table}", params={"select": "created_at", "order": "created_at.desc", "limit": "1"},
        headers={**_headers(), "Prefer": "count=exact"},
    )
    response.raise_for_status()
    rows = response.json()
    return {"table": table, "rows": _total(response), "newest": rows[0]["created_at"] if rows else None}


async def count_rows(client: httpx.AsyncClient, table: str, **filters: str) -> int:
    response = await client.get(
        f"/rest/v1/{table}", params={"select": "id", "limit": "1", **filters},
        headers={**_headers(), "Prefer": "count=exact"},
    )
    response.raise_for_status()
    return _total(response) or 0


def days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")


async def _throwaway_counts(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    """Rows per throwaway kind in the archive, and how many are older than each age."""
    global _throwaway
    if _throwaway and time.monotonic() - _throwaway[0] < _COUNTS_TTL_S:
        return _throwaway[1]
    table = config.SUPABASE_ARCHIVE_TABLE
    result = [
        {
            "kind": kind,
            "rows": await count_rows(client, table, **{"or": path_filter((kind,)), **NOT_KEPT}),
            "older": {
                str(days): await count_rows(client, table, **{"or": path_filter((kind,)), "created_at": f"lt.{days_ago(days)}", **NOT_KEPT})
                for days in PURGE_AGES
            },
        } for kind in THROWAWAY
    ]
    _throwaway = (time.monotonic(), result)
    return result


def _project_of(path: str) -> str:
    if "://" in path:
        return path.partition("://")[0].replace("_", " ")   # context_note://... -> "context note"
    parts = path.split("/")
    return "/".join(parts[:2]) if len(parts) > 2 and parts[0] else "other"


async def _project_counts(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    global _projects
    if _projects and time.monotonic() - _projects[0] < _COUNTS_TTL_S:
        return _projects[1]
    counts: Counter[str] = Counter()
    offset = 0
    while True:
        response = await client.get(
            f"/rest/v1/{config.SUPABASE_VECTOR_TABLE}",
            params={"select": "path", "order": "id", "limit": str(_PAGE), "offset": str(offset)}, headers=_headers(),
        )
        response.raise_for_status()
        rows = response.json()
        counts.update(_project_of(row["path"]) for row in rows)
        if len(rows) < _PAGE:
            break
        offset += _PAGE
    result = [{"name": name, "rows": count} for name, count in counts.most_common(12)]
    _projects = (time.monotonic(), result)
    return result


async def _storage(client: httpx.AsyncClient) -> dict[str, Any]:
    """Sizes from context_engine_storage(); {} until that migration has been applied."""
    response = await client.post("/rest/v1/rpc/context_engine_storage", json={}, headers=_headers())
    if not response.is_success:
        log.debug("supabase storage sizes unavailable status=%d", response.status_code)
        return {}
    return response.json() or {}


async def search_table_size() -> dict[str, int] | None:
    """Rows and bytes of the search table, and bytes of the whole database. None when not known."""
    client = get_client()
    if client is None:
        return None
    try:
        storage = await _storage(client)
        table = (storage.get("tables") or {}).get(config.SUPABASE_VECTOR_TABLE)
        if not table or storage.get("database_bytes") is None:
            return None
        return {
            "rows": await count_rows(client, config.SUPABASE_VECTOR_TABLE),
            "bytes": table["data_bytes"] + table["index_bytes"],
            "database_bytes": storage["database_bytes"],
        }
    except Exception as exc:
        log.warning("supabase search_table_size failed: %s", exc)
        return None


async def database_stats() -> dict[str, Any] | None:
    """Rows, newest entry and size per table, and chunks per project. None when unavailable. Read-only."""
    client = get_client()
    if client is None:
        return None
    try:
        code, archive, storage = await asyncio.gather(
            _table_stats(client, config.SUPABASE_VECTOR_TABLE), _table_stats(client, config.SUPABASE_ARCHIVE_TABLE),
            _storage(client))
        for stats in (code, archive):
            stats["rows_last_7_days"] = await count_rows(client, stats["table"], created_at=f"gte.{days_ago(7)}")
        archive["throwaway"] = await _throwaway_counts(client)
        for stats in (code, archive):
            stats.update(storage.get("tables", {}).get(stats["table"], {}))
        return {
            "code": code, "archive": archive, "projects": await _project_counts(client),
            "database_bytes": storage.get("database_bytes"),
        }
    except Exception as exc:
        log.warning("supabase database_stats failed: %s", exc)
        return None


async def vector_row_count() -> int | None:
    client = get_client()
    if client is None:
        return None
    started = time.monotonic()
    try:
        r = await client.get(
            f"/rest/v1/{config.SUPABASE_VECTOR_TABLE}",
            params={"select": "id", "limit": "0"},
            headers={**_headers(), "Prefer": "count=exact"},
        )
        if r.status_code not in (200, 206):
            metrics.record_vector(
                operation="supabase_row_count",
                duration_ms=(time.monotonic() - started) * 1000,
                outcome=f"http_{r.status_code}",
            )
            return None
        content_range = r.headers.get("content-range", "")
        count = int(content_range.split("/")[1]) if "/" in content_range else None
        metrics.record_vector(
            operation="supabase_row_count",
            duration_ms=(time.monotonic() - started) * 1000,
            outcome="success",
        )
        return count
    except Exception as exc:
        metrics.record_vector(
            operation="supabase_row_count",
            duration_ms=(time.monotonic() - started) * 1000,
            outcome="error",
        )
        log.warning("supabase row count failed: %s", exc)
        return None


async def store_artifact(file_path: str) -> None:
    """
    Index a context-engine output artifact into the vector store.
    Fire-and-forget — called after every endpoint write. Never raises.
    """
    if not await is_available():
        return
    try:
        path = Path(file_path)
        if not path.exists():
            return
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            return

        chunks = chunk_text(content)
        await index_chunks(
            file_path, chunks, table=config.SUPABASE_ARCHIVE_TABLE, embed_label=path.name
        )
        log.debug("store_artifact done path=%s chunks=%d", path.name, len(chunks))
    except Exception as e:
        log.warning("store_artifact failed path=%s: %s", file_path, e)


def _run_filter(run_id: str) -> dict[str, str]:
    return {"path": f"eq.agent_run://agents/run/{run_id}"}


async def forget_run(run_id: str) -> int | None:
    """Delete one agent run from the archive. Returns rows deleted, or None when it failed."""
    response = await _table_request(
        "supabase_forget_run", "DELETE", config.SUPABASE_ARCHIVE_TABLE,
        prefer="return=minimal,count=exact", params=_run_filter(run_id),
    )
    return None if response is None else _total(response) or 0


async def keep_run(run_id: str) -> int | None:
    """Mark one agent run so the purge leaves it. Returns rows marked, or None when it failed."""
    table = config.SUPABASE_ARCHIVE_TABLE
    found = await _table_request(
        "supabase_keep_run", "GET", table, params={**_run_filter(run_id), "select": "metadata", "limit": "1"})
    if found is None:
        return None
    rows = found.json()
    if not rows:
        return 0
    marked = await _table_request(
        "supabase_keep_run", "PATCH", table, prefer="return=minimal,count=exact",
        params=_run_filter(run_id), json={"metadata": {**(rows[0]["metadata"] or {}), "keep": True}},
    )
    return None if marked is None else _total(marked) or 0


async def store_artifact_record(record_path: str, *, source_type: str = "artifact") -> list[str]:
    """
    Index a canonical artifact JSON record into the vector store.
    Returns a list of warning strings for any upsert failures (empty on full success).

    The vector table is still a derived cache. The path is namespaced so artifact
    memory can be distinguished from repo code chunks even before a richer vector
    schema is introduced.
    """
    warnings: list[str] = []
    if not await is_available():
        return warnings
    try:
        path = Path(record_path)
        if not path.exists():
            return warnings

        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return warnings

        try:
            record = json.loads(raw)
        except Exception:
            record = {}

        event_id = record.get("event_id") or path.stem
        tool = record.get("tool") or "unknown"
        vector_path = f"{source_type}://{tool}/{event_id}"
        response = record.get("response")
        if isinstance(response, dict) and response.get("stopped_reason") in config.UNVERIFIED_STOP_REASONS:
            # Memory is injected into later runs, so a rejected answer must not enter it.
            response = {**response, "final_answer": "[withheld: this answer was not verified]"}
        searchable = json.dumps(
            {
                "source_type": source_type,
                "event_id": event_id,
                "tool": tool,
                "status": record.get("status"),
                "request": record.get("request"),
                "response": response,
            },
            sort_keys=True,
            default=str,
        )

        chunks = chunk_text(searchable)
        # Curated notes are searched beside code; everything else is engine output.
        table = (
            config.SUPABASE_VECTOR_TABLE
            if source_type == "context_note"
            else config.SUPABASE_ARCHIVE_TABLE
        )
        _, _, errors = await index_chunks(vector_path, chunks, table=table)
        if errors:
            warnings.append(f"vector upsert failed for {vector_path} ({errors} chunks)")
        log.debug("store_artifact_record done path=%s chunks=%d warnings=%d", vector_path, len(chunks), len(warnings))
    except Exception as e:
        msg = f"store_artifact_record failed for {record_path}: {e}"
        warnings.append(msg)
        log.warning("store_artifact_record failed path=%s: %s", record_path, e)
    return warnings
