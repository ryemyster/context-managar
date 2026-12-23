import json
import os
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app import artifact_store, config, markdown_writer
from app import supabase_vector
from app.routes.repo import store_context_note
from app.models import StoreContextNoteRequest


class ArtifactStoreTests(unittest.TestCase):
    def test_write_record_creates_json_event_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_output = config.OUTPUT_DIR
            config.OUTPUT_DIR = Path(tmp)
            try:
                meta = artifact_store.write_record(
                    tool="agents/issue-auditor",
                    request={"repo": "ryemyster/ShaleYeah"},
                    response={"status": "complete"},
                    markdown="# Audit",
                    status="complete",
                )

                record_path = Path(meta["record"])
                markdown_path = Path(meta["markdown"])
                event_log = Path(meta["event_log"])

                self.assertTrue(record_path.exists())
                self.assertTrue(markdown_path.exists())
                self.assertTrue(event_log.exists())

                record = json.loads(record_path.read_text(encoding="utf-8"))
                self.assertEqual(record["tool"], "agents/issue-auditor")
                self.assertEqual(record["response"]["status"], "complete")

                event = json.loads(event_log.read_text(encoding="utf-8").strip())
                self.assertEqual(event["event_id"], meta["event_id"])
                self.assertEqual(event["record"], str(record_path))
            finally:
                config.OUTPUT_DIR = original_output

    def test_store_artifact_record_uses_typed_vector_path(self):
        async def run_test():
            with tempfile.TemporaryDirectory() as tmp:
                record_path = Path(tmp) / "record.json"
                record_path.write_text(
                    json.dumps(
                        {
                            "event_id": "context-123",
                            "tool": "context",
                            "status": "complete",
                            "request": {"task": "test"},
                            "response": {"summary": "ok"},
                        }
                    ),
                    encoding="utf-8",
                )

                upserts = []

                async def fake_upsert(rows, table):
                    upserts.extend(rows)
                    return True

                with (
                    patch("app.supabase_vector.is_available", AsyncMock(return_value=True)),
                    patch("app.supabase_vector._indexed_rows", AsyncMock(return_value={})),
                    patch(
                        "app.inference.service.inference.embed_batch",
                        AsyncMock(side_effect=lambda texts: [[0.1, 0.2] for _ in texts]),
                    ),
                    patch("app.supabase_vector._upsert_rows", fake_upsert),
                ):
                    await supabase_vector.store_artifact_record(str(record_path), source_type="context_record")

                self.assertTrue(upserts)
                self.assertEqual(upserts[0]["path"], "context_record://context/context-123")
                self.assertIn('"source_type": "context_record"', upserts[0]["chunk"])

        import asyncio

        asyncio.run(run_test())

    def test_store_context_note_returns_markdown_artifact_and_retrieval_hints(self):
        async def run_test():
            with tempfile.TemporaryDirectory() as tmp:
                original_output = config.OUTPUT_DIR
                config.OUTPUT_DIR = Path(tmp)
                try:
                    req = StoreContextNoteRequest(
                        title="ShaleYeah GitHub Project Plan Snapshot",
                        content="Milestone 06 plan and architecture notes.",
                        source="github",
                        tags=["plan", "architecture", "milestone-06"],
                        repo="ryemyster/ShaleYeah",
                        scope="repo",
                    )
                    with patch(
                        "app.routes.repo.supabase_vector.store_artifact_record",
                        AsyncMock(return_value=[]),
                    ) as store_record:
                        result = await store_context_note(req)

                    self.assertTrue(result["artifact_id"].startswith("context_note-"))
                    self.assertTrue(result["artifact_path"].endswith(".md"))
                    self.assertEqual(result["retrieval_hints"]["filters"]["repo"], "ryemyster/ShaleYeah")
                    self.assertIn("milestone-06", result["retrieval_hints"]["vector_query"])
                    markdown_path = Path(result["artifact_path"])
                    self.assertTrue(markdown_path.exists())
                    self.assertIn("## Content", markdown_path.read_text(encoding="utf-8"))
                    store_record.assert_awaited_once()
                finally:
                    config.OUTPUT_DIR = original_output

        import asyncio

        asyncio.run(run_test())


def test_close_interrupted_runs_marks_only_running_records(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    pending = artifact_store.write_pending_record(tool="agents/run", request={"task": "t"})
    done = artifact_store.write_record(tool="agents/run", request={}, response={"a": 1}, status="verified")

    assert artifact_store.close_interrupted_runs() == 1

    closed = json.loads(Path(pending["record"]).read_text())
    assert closed["status"] == "error"
    assert "restarted" in closed["response"]["warnings"][0]
    assert json.loads(Path(done["record"]).read_text())["status"] == "verified"
    assert artifact_store.close_interrupted_runs() == 0


def test_eviction_covers_records_but_keeps_notes_events_and_recent_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(config, "ARTIFACTS_MAX_MB", 1)
    (tmp_path / "records").mkdir()
    (tmp_path / "markdown").mkdir()
    old = time.time() - 10 * 86400

    def make(name, age):
        path = tmp_path / name
        path.write_text("x" * 400_000)
        os.utime(path, (age, age))
        return path

    note = make("markdown/context_note-1.md", old - 100)
    events = make("events.jsonl", old - 100)
    oldest = make("records/agents-run-1.json", old)
    newer = make("records/agents-run-2.json", old + 50)
    recent = make("records/agents-run-3.json", time.time())

    markdown_writer._evict_if_needed()

    assert not oldest.exists() and not newer.exists()
    assert note.exists() and events.exists() and recent.exists()


if __name__ == "__main__":
    unittest.main()
