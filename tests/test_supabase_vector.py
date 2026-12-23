"""Vector store behavior against a fake PostgREST table. No network."""

import json
import re

import httpx
import pytest

from app import config, supabase_vector as sv


class FakeTable:
    """Enough of PostgREST to exercise lookup, upsert on chunk_hash, and delete."""

    def __init__(self):
        self.rows: dict[str, dict] = {}   # chunk_hash -> row
        self.requests: list[httpx.Request] = []
        self.fail_with: int | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if "/rpc/" in request.url.path:
            past = request.url.path.endswith("_archive")
            return httpx.Response(200, json=[
                {"path": "agent_run://1" if past else "a.py", "chunk": "", "similarity": s}
                for s in ((0.9, 0.5) if past else (0.7, 0.6))
            ])
        if self.fail_with:
            return httpx.Response(self.fail_with, text="nope")
        params = request.url.params
        if request.method == "GET":
            path = params.get("path", "").removeprefix("eq.")
            return httpx.Response(200, json=[
                {"id": row["id"], "chunk_hash": h} for h, row in self.rows.items() if row["path"] == path
            ])
        if request.method == "POST":
            rows = json.loads(request.content)
            assert len({row["chunk_hash"] for row in rows}) == len(rows)
            for row in rows:
                if row["chunk_hash"] in self.rows and params.get("on_conflict") != "chunk_hash":
                    return httpx.Response(409)
                self.rows[row["chunk_hash"]] = {**row, "id": f"uuid-{row['chunk_hash'][:8]}"}
            return httpx.Response(201)
        ids = set(re.fullmatch(r"in\.\((.*)\)", params["id"]).group(1).split(","))
        self.rows = {h: row for h, row in self.rows.items() if row["id"] not in ids}
        return httpx.Response(204)

    def count(self, method: str) -> int:
        return sum(request.method == method for request in self.requests)


@pytest.fixture
def table(monkeypatch):
    fake = FakeTable()
    client = httpx.AsyncClient(base_url="http://db", transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(sv, "get_client", lambda: client)
    monkeypatch.setattr(config, "SUPABASE_SERVICE_ROLE_KEY", "test")
    monkeypatch.setattr(sv, "_vector_ready", False)
    monkeypatch.setattr(sv, "_vector_checked_at", None)
    batches = []

    async def embed_batch(texts):
        batches.append(texts)
        return [[0.1] for _ in texts]

    monkeypatch.setattr(sv.inference, "embed_batch", embed_batch)
    fake.batches = batches
    return fake


@pytest.mark.asyncio
async def test_index_chunks_batches_and_skips_what_is_stored(table):
    chunks = [f"chunk {n}" for n in range(70)] + ["chunk 0", "  "]

    assert await sv.index_chunks("a.py", chunks) == (70, 0, 0)
    assert [len(batch) for batch in table.batches] == [32, 32, 6]
    assert table.batches[0][0] == "a.py\nchunk 0"
    assert (table.count("GET"), table.count("POST")) == (1, 3)

    assert await sv.index_chunks("a.py", chunks) == (0, 70, 0)
    assert table.count("POST") == 3


@pytest.mark.asyncio
async def test_force_reindex_overwrites_instead_of_conflicting(table):
    await sv.index_chunks("a.py", ["one", "two"])

    assert await sv.index_chunks("a.py", ["one", "two"], force=True) == (2, 0, 0)
    assert len(table.rows) == 2


@pytest.mark.asyncio
async def test_prune_removes_only_this_paths_stale_chunks(table):
    await sv.index_chunks("a.py", ["old", "same"])
    await sv.index_chunks("b.py", ["old"])

    await sv.index_chunks("a.py", ["same", "new"], prune=True)

    assert sorted((row["path"], row["chunk"]) for row in table.rows.values()) == [
        ("a.py", "new"), ("a.py", "same"), ("b.py", "old"),
    ]


@pytest.mark.asyncio
async def test_prune_is_skipped_when_storing_failed(table, monkeypatch):
    await sv.index_chunks("a.py", ["old"])

    async def no_vectors(texts):
        return None

    monkeypatch.setattr(sv.inference, "embed_batch", no_vectors)
    assert await sv.index_chunks("a.py", ["new"], prune=True) == (0, 0, 1)
    assert table.count("DELETE") == 0
    assert [row["chunk"] for row in table.rows.values()] == ["old"]


@pytest.mark.asyncio
async def test_nothing_is_embedded_when_the_store_is_unreachable(table):
    table.fail_with = 503
    assert await sv.index_chunks("a.py", ["one", "two"]) == (0, 0, 2)
    assert table.batches == []


@pytest.mark.asyncio
async def test_a_failed_availability_check_is_retried(table, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(sv.time, "monotonic", lambda: clock[0])
    table.fail_with = 503
    assert await sv.is_available() is False

    table.fail_with = None
    clock[0] += 5
    assert await sv.is_available() is False  # still trusting the recent failure
    clock[0] += sv._RECHECK_AFTER_S
    assert await sv.is_available() is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("source_type", "table_name"), [
    ("context_note", "code_embeddings"), ("agent_run", "code_embeddings_archive"),
])
async def test_only_curated_notes_are_indexed_beside_code(table, tmp_path, source_type, table_name):
    record = tmp_path / "r.json"
    record.write_text(json.dumps({"event_id": "1", "tool": "t", "response": {"x": "y"}}))

    assert await sv.store_artifact_record(str(record), source_type=source_type) == []

    posted = [r.url.path for r in table.requests if r.method == "POST"]
    assert posted == [f"/rest/v1/{table_name}"]


@pytest.mark.asyncio
async def test_memory_search_merges_past_runs_by_similarity(table):
    rows = await sv.search_memory([0.1], limit=3)
    assert [(row["path"], row["similarity"]) for row in rows] == [
        ("agent_run://1", 0.9), ("a.py", 0.7), ("a.py", 0.6),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("stopped_reason", "remembered"), [
    ("final_answer", True),
    ("verification_failed", False),
    ("verification_unavailable", False),
])
async def test_unverified_answers_stay_out_of_memory(table, tmp_path, stopped_reason, remembered):
    record = tmp_path / "run.json"
    record.write_text(json.dumps({
        "event_id": "run-1", "tool": "agents/run",
        "response": {"stopped_reason": stopped_reason, "final_answer": "The limit is 42."},
    }))
    assert await sv.store_artifact_record(str(record), source_type="agent_run") == []

    stored = "".join(row["chunk"] for row in table.rows.values())
    assert stopped_reason in stored
    assert ("The limit is 42." in stored) is remembered
    assert "The limit is 42." in record.read_text()     # the caller's copy is untouched
