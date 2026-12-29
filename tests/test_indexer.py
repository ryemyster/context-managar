"""Tests for /index — every file is covered, deleted files are retired safely, and space is checked first."""

import json
import os
import shutil
import sys
from unittest.mock import AsyncMock

import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app import config, indexer, supabase_vector as sv
from app.main import app

MB = 1024 * 1024


class FakeDb:
    """Both tables behind PostgREST. Rows are keyed by id."""

    def __init__(self):
        self.tables = {"code": {}, "archive": {}}
        self.next_id = 0
        self.fail = set()          # (method, table) pairs that return an error
        self.database_mb = 100

    def add(self, table, path, chunk):
        self.next_id += 1
        row_id = f"{self.next_id:06d}"
        self.tables[table][row_id] = {
            "id": row_id, "path": path, "chunk": chunk, "chunk_hash": sv.chunk_hash(path, chunk),
            "embedding": "[0.1]", "metadata": {}, "created_at": "2026-01-01T00:00:00"}

    def paths(self, table="code"):
        return {row["path"] for row in self.tables[table].values()}

    def handle(self, request):
        name = request.url.path.rsplit("/", 1)[1]
        if name == "context_engine_storage":
            return httpx.Response(200, json={"database_bytes": self.database_mb * MB, "tables": {
                "code": {"data_bytes": 5 * MB, "index_bytes": 5 * MB}}})
        if (request.method, name) in self.fail:
            return httpx.Response(500)
        rows, params = self.tables[name], request.url.params
        if request.method == "POST":
            hashes = {row["chunk_hash"] for row in rows.values()}
            for row in json.loads(request.content):
                if row["chunk_hash"] not in hashes:
                    self.add(name, row["path"], row["chunk"])
            return httpx.Response(201)
        found = [rows[key] for key in sorted(rows)]
        for key, value in params.multi_items():
            operator, _, operand = value.partition(".")
            if key not in ("id", "path"):
                continue
            if operator == "in":
                found = [row for row in found if row[key] in operand[1:-1].split(",")]
            elif operator == "gt":
                found = [row for row in found if row[key] > operand]
            elif operator == "eq":
                found = [row for row in found if row[key] == operand]
            else:   # LIKE, where "_" matches any character
                stem = operand.rstrip("*")
                found = [row for row in found if len(row[key]) >= len(stem) and all(a in ("_", b) for a, b in zip(stem, row[key]))]
        if request.method == "DELETE":
            for row in found:
                del rows[row["id"]]
            return httpx.Response(204)
        total = len(found)
        return httpx.Response(200, json=found[: int(params.get("limit", 1000))], headers={"content-range": f"0-0/{total}"})


@pytest.fixture
def db(tmp_path, monkeypatch):
    fake = FakeDb()
    project = tmp_path / "repos" / "owner" / "my_app"
    (project / "src").mkdir(parents=True)
    for n in range(130):   # more than the old limit of 80
        (project / "src" / f"f{n:03d}.py").write_text(f"value = {n}\n")
    for name, value in {
        "REPO_ROOT": tmp_path / "repos", "OUTPUT_DIR": tmp_path / "out", "SUPABASE_VECTOR_TABLE": "code",
        "SUPABASE_ARCHIVE_TABLE": "archive", "SUPABASE_DB_LIMIT_MB": 500, "MAX_FILES_PER_SCAN": 80,
    }.items():
        monkeypatch.setattr(config, name, value)
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle), base_url="http://db")
    monkeypatch.setattr(sv, "get_client", lambda: client)
    monkeypatch.setattr(sv, "_vector_ready", True)
    monkeypatch.setattr(sv, "_PAGE", 40)   # several pages
    monkeypatch.setattr(indexer, "_lock", __import__("asyncio").Lock())
    embed = AsyncMock(side_effect=lambda texts: [[0.1]] * len(texts))
    monkeypatch.setattr(sv.inference, "embed_batch", embed)
    fake.project, fake.embed = project, embed
    return fake


@pytest.mark.asyncio
async def test_every_file_is_indexed_and_a_second_run_does_nothing(db):
    result = await indexer.run(["owner/my_app"])
    assert (result["files"], result["indexed"], result["errors"]) == (130, 130, 0)
    assert len(db.paths()) == 130
    calls = db.embed.await_count
    again = await indexer.run(["owner/my_app"])
    assert (again["indexed"], again["skipped"], again["files_changed"]) == (0, 130, 0)
    assert db.embed.await_count == calls


@pytest.mark.asyncio
async def test_a_deleted_or_renamed_file_moves_to_the_archive(db):
    await indexer.run(["owner/my_app"])
    (db.project / "src" / "f000.py").unlink()
    (db.project / "src" / "f001.py").rename(db.project / "src" / "renamed.py")
    result = await indexer.run(["owner/my_app"])
    assert result["removed_files"] == ["owner/my_app/src/f000.py", "owner/my_app/src/f001.py"]
    assert "owner/my_app/src/renamed.py" in db.paths()
    assert not {"owner/my_app/src/f000.py", "owner/my_app/src/f001.py"} & db.paths()
    assert db.paths("archive") == {"owner/my_app/src/f000.py", "owner/my_app/src/f001.py"}


@pytest.mark.asyncio
async def test_a_changed_file_replaces_its_old_chunks(db):
    await indexer.run(["owner/my_app"])
    (db.project / "src" / "f000.py").write_text("value = 'new'\n")
    result = await indexer.run(["owner/my_app"])
    assert (result["files_changed"], result["indexed"]) == (1, 1)
    chunks = [row["chunk"] for row in db.tables["code"].values() if row["path"].endswith("f000.py")]
    assert len(chunks) == 1 and "new" in chunks[0]


@pytest.mark.asyncio
async def test_rows_outside_the_request_are_never_touched(db):
    others = ["owner/myXapp/src/gone.py", "owner/my_app2/gone.py", "context_note://context_note/1", "other/repo/gone.py"]
    for path in others:
        db.add("code", path, "text")
    await indexer.run(["owner/my_app"])
    assert set(others) <= db.paths()
    await indexer.run(["."])   # everything: still no notes, and no project whose folder is missing
    assert set(others) <= db.paths() and db.paths("archive") == set()


@pytest.mark.asyncio
async def test_a_missing_folder_removes_nothing(db):
    await indexer.run(["owner/my_app"])
    shutil.rmtree(db.project)
    result = await indexer.run(["owner/my_app"])
    assert result["missing_paths"] == ["owner/my_app"] and result["errors"] == 1
    assert len(db.paths()) == 130


def test_no_permission_is_not_the_same_as_gone(db, monkeypatch):
    assert indexer._is_gone("owner/my_app/src/nope.py") is True
    assert indexer._is_gone("owner/my_app/src/f000.py") is False
    monkeypatch.setattr(indexer.os, "lstat", lambda _: (_ for _ in ()).throw(PermissionError()))
    assert indexer._is_gone("owner/my_app/src/nope.py") is False


@pytest.mark.asyncio
async def test_a_failed_copy_keeps_the_original(db):
    await indexer.run(["owner/my_app"])
    (db.project / "src" / "f000.py").unlink()
    db.fail = {("POST", "archive")}
    result = await indexer.run(["owner/my_app"])
    assert result["errors"] == 1 and result["files_removed"] == 0
    assert "owner/my_app/src/f000.py" in db.paths()


@pytest.mark.asyncio
async def test_unreadable_stored_rows_stop_the_run(db):
    db.fail = {("GET", "code")}
    result = await indexer.run(["owner/my_app"])
    assert result["refused"] is True and db.paths() == set()
    db.embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_run_that_does_not_fit_is_refused_before_any_change(db):
    db.add("code", "owner/my_app/src/old.py", "one row of 10 MB")   # so 130 new rows need 1,300 MB
    result = await indexer.run(["owner/my_app"])
    assert result["refused"] is True
    assert "needs about 1300 MB but only 300 MB is free" in result["reason"]
    assert db.paths() == {"owner/my_app/src/old.py"} and db.paths("archive") == set()
    db.embed.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_full_database_can_still_drop_deleted_files(db):
    await indexer.run(["owner/my_app"])
    (db.project / "src" / "f000.py").unlink()
    db.database_mb = 490
    result = await indexer.run(["owner/my_app"])
    assert result["refused"] is False and result["files_removed"] == 1


@pytest.mark.asyncio
async def test_preview_reports_the_plan_and_changes_nothing(db):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as http:
        body = (await http.post("/index", json={"paths": ["owner/my_app"], "dry_run": True})).json()
    assert (body["files"], body["new_chunks"], body["indexed"], body["dry_run"]) == (130, 130, 0, True)
    assert body["needed_bytes"] == 130 * indexer.DEFAULT_ROW_BYTES
    assert db.paths() == set()
    assert "Preview only" in (config.OUTPUT_DIR / "index-report.md").read_text()


@pytest.mark.asyncio
async def test_worktree_copies_of_a_project_are_not_indexed(db):
    copy = db.project / ".claude" / "worktrees" / "fix-1" / "src"
    copy.mkdir(parents=True)
    (copy / "f000.py").write_text("value = 0\n")
    result = await indexer.run(["owner/my_app"])
    assert result["files"] == 130 and not any("worktrees" in path for path in db.paths())


@pytest.mark.asyncio
async def test_large_json_is_left_out_and_its_old_rows_are_archived(db):
    await indexer.run(["owner/my_app"])
    big, small = db.project / "observed.json", db.project / "package.json"
    big.write_text("[" + "1," * indexer.MAX_JSON_CHARS + "1]")
    small.write_text('{"name": "my_app"}')
    db.add("code", "owner/my_app/observed.json", "[1,1")   # stored before this rule existed
    result = await indexer.run(["owner/my_app"])
    assert (result["files"], result["data_files_skipped"]) == (131, 1)
    assert result["data_files"] == ["owner/my_app/observed.json"]
    assert "owner/my_app/package.json" in db.paths()
    assert "owner/my_app/observed.json" not in db.paths()
    assert db.paths("archive") == {"owner/my_app/observed.json"}


@pytest.mark.asyncio
async def test_secret_files_are_left_out_and_their_old_rows_leave_search(db):
    await indexer.run(["owner/my_app"])
    (db.project / "credentials.json").write_text('{"key": "x"}')
    db.add("code", "owner/my_app/credentials.json", '{"key": "x"}')   # stored before this rule existed
    result = await indexer.run(["owner/my_app"])
    assert (result["files"], result["removed_files"]) == (130, ["owner/my_app/credentials.json"])
    assert "owner/my_app/credentials.json" not in db.paths() and len(db.paths()) == 130
