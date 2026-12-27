"""Tests for restore_archive.py — a purge backup can be loaded back, completely and more than once."""

import gzip
import json
import os
import sys
from unittest.mock import AsyncMock

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

import restore_archive
from app import config

ROWS = [{"id": str(n), "path": f"agent_run://agents/run/{n % 3}", "chunk": f"text {n}", "chunk_hash": f"h{n}",
         "metadata": {}, "created_at": "2026-01-01T00:00:00", "archived_at": None} for n in range(100)]


@pytest.fixture
def table(tmp_path, monkeypatch):
    rows = {"h0": {"chunk_hash": "h0"}}

    def handle(request):
        if request.method == "GET":
            wanted = request.url.params["chunk_hash"][4:-1].split(",")
            return httpx.Response(200, json=[{"chunk_hash": h} for h in wanted if h in rows])
        for row in json.loads(request.content):
            rows.setdefault(row["chunk_hash"], row)
        return httpx.Response(201)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://db")
    monkeypatch.setattr(restore_archive, "get_client", lambda: client)
    monkeypatch.setattr(restore_archive, "search_table_size", AsyncMock(return_value={"database_bytes": 0, "bytes": 1, "rows": 1}))
    monkeypatch.setattr(restore_archive.inference, "embed_batch", AsyncMock(side_effect=lambda texts: [[0.5]] * len(texts)))
    monkeypatch.setattr(config, "SUPABASE_DB_LIMIT_MB", 500)
    source = tmp_path / "saved.jsonl.gz"
    with gzip.open(source, "wt") as out:
        out.writelines(json.dumps(row) + "\n" for row in ROWS)
    return rows, source


@pytest.mark.asyncio
async def test_counting_changes_nothing(table):
    rows, source = table
    assert await restore_archive.restore(source, "", apply=False) == 0
    assert set(rows) == {"h0"}


@pytest.mark.asyncio
async def test_every_missing_row_comes_back_once(table):
    rows, source = table
    assert await restore_archive.restore(source, "", apply=True) == 0
    assert len(rows) == 100
    assert rows["h5"] == {"path": ROWS[5]["path"], "chunk": "text 5", "chunk_hash": "h5", "metadata": {},
                          "created_at": "2026-01-01T00:00:00", "embedding": [0.5]}
    calls = restore_archive.inference.embed_batch.await_count
    assert await restore_archive.restore(source, "", apply=True) == 0
    assert restore_archive.inference.embed_batch.await_count == calls


@pytest.mark.asyncio
async def test_only_matching_rows_are_restored(table):
    rows, source = table
    await restore_archive.restore(source, "run/1", apply=True)
    assert {row["path"] for row in rows.values() if "path" in row} == {"agent_run://agents/run/1"}


@pytest.mark.asyncio
async def test_a_restore_that_does_not_fit_is_refused(table, monkeypatch):
    rows, source = table
    monkeypatch.setattr(restore_archive, "search_table_size", AsyncMock(return_value={"database_bytes": 400 * 1024 * 1024}))
    assert await restore_archive.restore(source, "", apply=True) == 1
    assert set(rows) == {"h0"}
