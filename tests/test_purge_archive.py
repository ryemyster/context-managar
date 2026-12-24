"""Tests for purge_archive.py — nothing is deleted without a saved copy and a typed confirmation."""

import gzip
import json
import os
import sys

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

import purge_archive
from app import config
from app.archive_policy import kind_of, path_filter


class FakeTable:
    def __init__(self, rows):
        self.rows = {f"{n:04d}": {"id": f"{n:04d}", "path": f"agent_run://agents/run/{n}", "chunk": "text"} for n in range(rows)}
        self.deletes = []
        self.lose_rows = False

    def handle(self, request):
        assert request.url.path == "/rest/v1/archive"
        params = request.url.params
        if request.method == "DELETE":
            ids = params["id"][4:-1].split(",")
            self.deletes.append(ids)
            removed = [self.rows.pop(row_id) for row_id in ids]
            return httpx.Response(204, headers={"content-range": f"*/{len(removed)}"})
        if params["select"] == "id" and "or" not in params:
            return httpx.Response(206, json=[], headers={"content-range": f"0-0/{len(self.rows) + 40}"})
        assert params["created_at"].startswith("lt.")
        found = sorted(self.rows)
        if params["select"] == "id":
            assert params["metadata->>keep"] == "is.null"   # runs marked keep never count as throwaway
            count = len(found) if params["or"] == path_filter(("Agent runs",)) else 0
            return httpx.Response(206, json=[], headers={"content-range": f"0-0/{count}"})
        assert params["metadata->>keep"] == "is.null"
        assert params["or"] == path_filter()   # rows are only ever fetched through the allowlist
        after = params.get("id", "gt.")[3:]
        page = [self.rows[row_id] for row_id in found if row_id > after][: int(params["limit"])]
        return httpx.Response(200, json=page[:-1] if self.lose_rows else page)


@pytest.fixture
def table(monkeypatch):
    fake = FakeTable(1203)
    monkeypatch.setattr(config, "SUPABASE_ARCHIVE_TABLE", "archive")
    monkeypatch.setattr(config, "SUPABASE_VECTOR_TABLE", "code")
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle), base_url="http://db")
    monkeypatch.setattr(purge_archive, "get_client", lambda: client)
    return fake


def never(_prompt):
    raise AssertionError("must not ask")


@pytest.mark.asyncio
async def test_without_apply_it_only_counts(table, tmp_path, capsys):
    assert await purge_archive.purge(90, False, tmp_path, ask=never) == 0
    out = capsys.readouterr().out
    assert "1,203" in out and "Staying in the table:         40" in out
    assert table.deletes == [] and list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_apply_saves_every_row_then_deletes_exactly_those(table, tmp_path):
    before = dict(table.rows)
    assert await purge_archive.purge(90, True, tmp_path, ask=lambda _: "delete 1203") == 0
    saved_file, = tmp_path.iterdir()
    with gzip.open(saved_file, "rt") as saved:
        rows = [json.loads(line) for line in saved]
    assert {row["id"]: row for row in rows} == before
    assert table.rows == {}
    assert max(map(len, table.deletes)) <= purge_archive.DELETE_BATCH


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["", "yes", "delete", "delete 1202"])
async def test_anything_but_the_exact_confirmation_deletes_nothing(table, tmp_path, reply):
    assert await purge_archive.purge(90, True, tmp_path, ask=lambda _: reply) == 1
    assert table.deletes == [] and len(table.rows) == 1203


@pytest.mark.asyncio
async def test_an_incomplete_copy_stops_the_purge(table, tmp_path):
    table.lose_rows = True
    assert await purge_archive.purge(90, True, tmp_path, ask=never) == 1
    assert table.deletes == []


@pytest.mark.asyncio
async def test_it_refuses_the_search_table(table, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SUPABASE_VECTOR_TABLE", "archive")
    assert await purge_archive.purge(90, True, tmp_path, ask=never) == 1
    assert table.deletes == []


def test_recent_rows_cannot_be_purged(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["purge", "--older-than", "3"])
    with pytest.raises(SystemExit):
        purge_archive.main()


@pytest.mark.parametrize("path, kind", [
    ("agent_run://agents/run/agents-run-1", "Agent runs"),
    ("/Users/me/Library/Application Support/context-store/artifacts/agent-why.md", "Agent runs"),
    ("/Users/me/Library/Application Support/context-store/artifacts/diff-1.md", "Diff reviews"),
    ("/x/context-store/artifacts/context-bundle.md", "Searches and reports"),
    ("context_note://context_note/context_note-1", None),
    ("/x/context-store/artifacts/markdown/context_note-1.md", None),
    ("agent_run://agents/issue-auditor/1", None),
    ("ascendvent/ascendvent-planning/strategy/2027.md", None),
    ("owner/repo/docs/diff-review.md", None),
    ("something://new", None),
    ("", None),
])
def test_only_named_kinds_are_throwaway(path, kind):
    assert kind_of(path) == kind


@pytest.mark.asyncio
async def test_a_row_that_must_be_kept_stops_everything(table, tmp_path):
    """Even if the database returned one by mistake."""
    table.rows["0700"]["path"] = "ascendvent/ascendvent-planning/strategy.md"
    with pytest.raises(ValueError, match="must be kept"):
        await purge_archive.purge(30, True, tmp_path, ask=never)
    assert table.deletes == []
