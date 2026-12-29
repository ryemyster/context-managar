"""
notes.py — list, open, replace, archive, restore and expire curated notes.

A note's JSON record on disk is the original; the rows in the search table and the
word index are copies made from it. A note that is no longer current keeps its
record, so its text can always be opened or put back. Only its copies leave search.

Saving or replacing a note can stop halfway, for example while the embedding model is
down. The record then says "unfinished", and finish_all() completes it later.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import artifact_store, config, keyword_index, supabase_vector
from .logger import log

_ID = re.compile(r"context_note-[0-9a-f]{16}")
STATES = ("active", "replaced", "archived", "expired")
SESSION_NOTE_DAYS = 14       # a session note without its own end date leaves search after this
_lock = asyncio.Lock()       # two changes to one note must not interleave


class NoteError(Exception):
    """The request cannot be carried out; nothing was changed."""


def _records() -> Path:
    return config.OUTPUT_DIR / "records"


def search_path(note_id: str) -> str:
    return f"context_note://context_note/{note_id}"


def _load(note_id: str) -> dict[str, Any]:
    if not _ID.fullmatch(note_id):
        raise NoteError(f"{note_id!r} is not a note id; it starts with context_note-")
    try:
        return json.loads((_records() / f"{note_id}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NoteError(f"there is no note {note_id}") from None
    except (OSError, ValueError) as exc:
        raise NoteError(f"note {note_id} could not be read: {exc}") from exc


def _save(record: dict[str, Any]) -> None:
    path = _records() / f"{record['event_id']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _view(record: dict[str, Any], full: bool = False) -> dict[str, Any]:
    note, life = record.get("request") or {}, record.get("note_state") or {}
    content = str(note.get("content") or "")
    shown = {
        "id": record["event_id"],
        "title": note.get("title") or "",
        "repo": keyword_index.note_repo(note.get("repo")),
        "scope": note.get("scope") or "",
        "tags": note.get("tags") or [],
        "source": note.get("source") or "",
        "created_at": record.get("timestamp"),
        "expires_at": note.get("expires_at"),
        "state": life.get("state", "active"),
        "in_search": life.get("state", "active") == "active" and not record.get("unfinished"),
        "changed_at": life.get("at"),
        "reason": life.get("reason", ""),
        "replaces": note.get("replaces"),
        "replaced_by": life.get("replaced_by"),
        "excerpt": " ".join(content.split())[:200],
    }
    return {**shown, "content": content} if full else shown


def _all() -> list[dict[str, Any]]:
    found = []
    for path in _records().glob("context_note-*.json"):
        try:
            found.append(_load(path.stem))
        except NoteError as exc:
            log.debug("note skipped: %s", exc)
    return found


def list_notes(repo: str = "", scope: str = "", tag: str = "", state: str = "active", limit: int = 100) -> dict[str, Any]:
    """Newest first. state "" lists every state."""
    repo = keyword_index.note_repo(repo)
    notes = [_view(record) for record in _all()]
    counts = {name: sum(note["state"] == name for note in notes) for name in STATES}
    chosen = [
        note for note in notes
        if (not repo or note["repo"] == repo) and (not scope or note["scope"] == scope)
        and (not tag or tag in note["tags"]) and (not state or note["state"] == state)
    ]
    chosen.sort(key=lambda note: note["created_at"] or "", reverse=True)
    return {"notes": chosen[:limit], "total": len(chosen), "counts": counts}


def open_note(note_id: str) -> dict[str, Any]:
    return _view(_load(note_id), full=True)


def with_expiry(note: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """The note with its end date: the one asked for, or a set number of days for a session note."""
    days = note.pop("expires_in_days", None)
    if days is None and note.get("scope") == "session":
        days = SESSION_NOTE_DAYS
    if days is not None:
        end = (now or datetime.now(timezone.utc)) + timedelta(days=days)
        note["expires_at"] = end.strftime("%Y-%m-%dT%H:%M:%SZ")
    return note


async def _leave_search(record: dict[str, Any], state: str, reason: str = "", replaced_by: str | None = None) -> None:
    path = search_path(record["event_id"])
    stored = await supabase_vector.stored_rows(path)
    if stored is None:
        raise NoteError("the search table could not be reached; nothing was changed")
    rows = [row for ids in stored.values() for row in ids.values()]
    if rows and not await supabase_vector.retire_rows(rows):
        raise NoteError("the note's rows could not be moved to the archive; try again")
    await asyncio.to_thread(keyword_index.remove, path)
    record["note_state"] = {"state": state, "at": artifact_store.utc_ts(), "reason": reason, "replaced_by": replaced_by}
    await asyncio.to_thread(_save, record)


async def archive(note_id: str, reason: str = "") -> dict[str, Any]:
    async with _lock:
        record = _load(note_id)
        if _view(record)["state"] == "active":
            await _leave_search(record, "archived", reason)
        return _view(record)


async def finish(note_id: str) -> list[str]:
    """Put a saved note in search, then retire the note it replaces. Returns what went wrong.

    In that order, and only when all of the new note is there: a failure leaves both
    versions in search rather than none.
    """
    async with _lock:
        record = _load(note_id)
        if _view(record)["state"] != "active":
            return []
        record["unfinished"] = True
        await asyncio.to_thread(_save, record)
        problems = await supabase_vector.store_artifact_record(
            str(_records() / f"{note_id}.json"), source_type="context_note")
        if not problems and not await supabase_vector.is_available():
            problems = ["the search table is not available"]
        if problems:
            return problems
        old_id = record["request"].get("replaces")
        if old_id and (_records() / f"{old_id}.json").exists():
            try:
                old = _load(old_id)
                if _view(old)["state"] == "active":
                    await _leave_search(old, "replaced", replaced_by=note_id)
            except NoteError as exc:
                return [f"the old note is still in search: {exc}"]
        del record["unfinished"]
        await asyncio.to_thread(_save, record)
        return []


async def finish_all() -> list[str]:
    """Try the unfinished notes again. Returns the ids of those that are done now."""
    done = []
    for record in await asyncio.to_thread(_all):
        if not record.get("unfinished") or _view(record)["state"] != "active":
            continue
        if problems := await finish(record["event_id"]):
            log.warning("note %s is still unfinished: %s", record["event_id"], "; ".join(problems))
        else:
            done.append(record["event_id"])
    if done:
        log.info("notes finished: %d", len(done))
    return done


def check_replaceable(note_id: str) -> dict[str, Any]:
    """The note's fields, for a replacement that changes only some of them."""
    record = _load(note_id)
    if (state := _view(record)["state"]) != "active":
        raise NoteError(f"note {note_id} is {state}; restore it first, or replace the current one")
    if record.get("unfinished"):
        raise NoteError(f"note {note_id} is saved but not in search yet, so it can't be replaced; try again later")
    return dict(record["request"])


async def restore(note_id: str) -> dict[str, Any]:
    async with _lock:
        record = _load(note_id)
        if _view(record)["state"] == "active":
            return _view(record)
        before = json.loads(json.dumps(record))
        record.pop("note_state", None)
        # Its end date has passed or no longer fits; whoever restores it wants it back.
        record["request"].pop("expires_at", None)
        await asyncio.to_thread(_save, record)
        warnings = await supabase_vector.store_artifact_record(
            str(_records() / f"{note_id}.json"), source_type="context_note")
        if warnings or not await supabase_vector.is_available():
            await asyncio.to_thread(_save, before)
            raise NoteError("the search table could not be written; the note was not restored")
        note = record["request"]
        await asyncio.to_thread(keyword_index.put_note, search_path(note_id), keyword_index.note_text(note), keyword_index.note_repo(note.get("repo")))
        return _view(record)


async def expire(now: datetime | None = None) -> list[str]:
    """Take notes out of search whose end date has passed. Returns their ids."""
    moment = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    done = []
    for record in await asyncio.to_thread(_all):
        view = _view(record)
        if view["state"] != "active" or not view["expires_at"] or view["expires_at"] > moment:
            continue
        async with _lock:
            try:
                await _leave_search(_load(view["id"]), "expired")
                done.append(view["id"])
            except NoteError as exc:
                log.warning("note %s did not expire: %s", view["id"], exc)
    if done:
        log.info("notes expired: %d", len(done))
    return done
