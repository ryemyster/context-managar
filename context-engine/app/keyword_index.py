"""
keyword_index.py — word search over the same chunks as the search table.

Search by meaning misses files whose exact words match the question, and the other
way round, so /vector-search uses both (hybrid_search.py). The words live in a local
SQLite file, which costs no cloud space. It holds nothing that cannot be rebuilt:
/index brings a project's part up to date from its files. Functions are blocking;
call them through asyncio.to_thread.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

from . import config
from .logger import log
from .utils import chunk_text

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, signature TEXT NOT NULL, repo TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    path UNINDEXED, name, body, text UNINDEXED, tokenize = "porter unicode61");
"""
_NAME_WEIGHT = 3.0     # a word in the file's path says more than one in its text
_MAX_WORDS = 40
_STOP = frozenset(
    "a after all an and any are as at be before but by can do does for from had has have how if in into is it its "
    "not now of on one only or so than that the their then there these they this to was were what when where which "
    "who why will with you your".split()
)
_write = threading.Lock()


def _connect() -> sqlite3.Connection:
    path: Path = config.KEYWORD_INDEX_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.executescript(_SCHEMA)
    return connection


def _split(text: str) -> str:
    """camelCase as separate words. The tokenizer already splits snake_case and paths."""
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)


def _signature(chunks: list[str]) -> str:
    return hashlib.sha256("\0".join(chunks).encode("utf-8", "replace")).hexdigest()[:32]


def _repo_of(path: str) -> str:
    return "" if "://" in path else "/".join(path.split("/")[:2])


def _under(prefix: str) -> tuple[str, tuple]:
    """SQL condition for a path itself and everything below it."""
    if not prefix:
        return "path NOT LIKE '%://%'", ()
    return "(path = ? OR substr(path, 1, ?) = ?)", (prefix, len(prefix) + 1, prefix + "/")


def _replace(connection: sqlite3.Connection, path: str, chunks: list[str], repo: str) -> None:
    connection.execute("DELETE FROM chunks WHERE path = ?", (path,))
    name = path if "://" not in path else ""
    connection.executemany(
        "INSERT INTO chunks (path, name, body, text) VALUES (?, ?, ?, ?)",
        [(path, _split(name), _split(chunk), chunk) for chunk in chunks if chunk.strip()],
    )
    connection.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?)", (path, _signature(chunks), repo))


def sync(prefix: str, files: dict[str, list[str]]) -> int:
    """Make the index hold exactly these files under prefix. Returns how many files changed."""
    with _write, closing(_connect()) as connection, connection:
        where, values = _under(prefix)
        known = dict(connection.execute(f"SELECT path, signature FROM files WHERE {where}", values))
        gone = [path for path in known if path not in files]
        changed = [path for path, chunks in files.items() if known.get(path) != _signature(chunks)]
        # One pass over the table instead of one per file: path is not indexed there.
        stale = {path for path in [*gone, *changed] if path in known}
        if stale:
            connection.execute("CREATE TEMP TABLE stale (path TEXT PRIMARY KEY)")
            connection.executemany("INSERT INTO stale VALUES (?)", [(path,) for path in stale])
            connection.execute("DELETE FROM chunks WHERE path IN (SELECT path FROM stale)")
            connection.execute("DELETE FROM files WHERE path IN (SELECT path FROM stale)")
        for path in changed:
            connection.executemany(
                "INSERT INTO chunks (path, name, body, text) VALUES (?, ?, ?, ?)",
                [(path, _split(path), _split(chunk), chunk) for chunk in files[path] if chunk.strip()],
            )
            connection.execute("INSERT INTO files VALUES (?, ?, ?)", (path, _signature(files[path]), _repo_of(path)))
        return len(gone) + len(changed)


def put_note(path: str, text: str, repo: str) -> None:
    with _write, closing(_connect()) as connection, connection:
        _replace(connection, path, chunk_text(text, chunk_size=500, overlap=50), repo)


def note_repo(value: object) -> str:
    """owner/repo for however a note names its project: that, a full path, or the bare name."""
    text = str(value or "").strip().rstrip("/")
    root = f"{config.REPO_ROOT}/"
    if text.startswith(root):
        return "/".join(text[len(root):].split("/")[:2])
    if text and "/" not in text and text not in {".", ".."}:
        try:
            homes = [owner.name for owner in config.REPO_ROOT.iterdir()
                     if not owner.name.startswith(".") and (owner / text).is_dir()]
        except OSError:
            homes = []
        if len(homes) == 1:
            return f"{homes[0]}/{text}"
    return text


def sync_notes(records: Path) -> int:
    """Add the notes whose records are on disk and that the index doesn't have yet, or has under another project."""
    known = note_repos()
    added = 0
    for item in records.glob("context_note-*.json"):
        path = f"context_note://context_note/{item.stem}"
        try:
            record = json.loads(item.read_text(encoding="utf-8"))
            if (record.get("note_state") or {}).get("state", "active") != "active":
                continue
            note = record["request"]
            repo = note_repo(note.get("repo"))
            if known.get(path) == repo:
                continue
            put_note(path, note_text(note), repo)
            added += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.debug("note not added to the keyword index path=%s: %s", item.name, exc)
    return added


def note_text(note: dict) -> str:
    return "\n".join([str(note.get("title") or ""), " ".join(note.get("tags") or []), str(note.get("content") or "")])


def remove(path: str) -> None:
    with _write, closing(_connect()) as connection, connection:
        connection.execute("DELETE FROM chunks WHERE path = ?", (path,))
        connection.execute("DELETE FROM files WHERE path = ?", (path,))


def note_repos() -> dict[str, str]:
    """{note path: repo it belongs to}"""
    with closing(_connect()) as connection:
        return dict(connection.execute("SELECT path, repo FROM files WHERE path LIKE 'context_note://%'"))


def words_of(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9]{2,}", _split(query).lower())
    return [word for word in dict.fromkeys(words) if word not in _STOP][:_MAX_WORDS]


def search(query: str, limit: int = 40, repo: str = "") -> list[dict]:
    """Best chunk of each matching file, best file first: [{path, chunk}]. [] when nothing can be searched."""
    words = words_of(query)
    if not words or not config.KEYWORD_INDEX_PATH.exists():
        return []
    where, values = ("AND path IN (SELECT path FROM files WHERE repo = ?)", (repo,)) if repo else ("", ())
    try:
        with closing(_connect()) as connection:
            rows = connection.execute(
                f"SELECT path, text FROM chunks WHERE chunks MATCH ? {where} "
                f"ORDER BY bm25(chunks, 0, {_NAME_WEIGHT}, 1.0) LIMIT ?",
                (" OR ".join(f'"{word}"' for word in words), *values, limit * 4),
            )
            best: dict[str, str] = {}
            for path, text in rows:
                best.setdefault(path, text)
    except sqlite3.Error as exc:   # search by meaning still works without it
        log.warning("keyword search failed: %s", exc)
        return []
    return [{"path": path, "chunk": text} for path, text in list(best.items())[:limit]]
