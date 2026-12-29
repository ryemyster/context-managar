"""
auto_index.py — keeps indexed projects up to date without anyone calling /index.

A project joins the list the first time /index completes for it. Every
AUTO_INDEX_MINUTES the files of each one are compared by size and time, which reads
no file contents; only a project where something changed is indexed again. It waits
while the engine is answering a question, and the space check in indexer.py still applies.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

from . import config, indexer, keyword_index, notes, supabase_vector
from .inference import inference
from .logger import log
from .repo_reader import rel_path, safe_resolve, walk_repo

_START_DELAY_S = 60
_state_lock = asyncio.Lock()


def _state_path() -> Path:
    return config.KEYWORD_INDEX_PATH.with_name("indexed-projects.json")


def projects() -> dict[str, dict]:
    """{path: {fingerprint, indexed_at, checked_at, problem}} for every project kept up to date."""
    try:
        return json.loads(_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(state: dict[str, dict]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
    temporary.replace(path)


def fingerprint(project: str) -> str | None:
    """Changes when a file is added, removed or edited. None when the folder is not there."""
    try:
        base = safe_resolve(project)
    except Exception:
        return None
    if not base.is_dir():
        return None
    digest = hashlib.sha256()
    for item in walk_repo(base):
        path = rel_path(item)
        if any(part in path for part in indexer.WORKTREE_DIRS):
            continue
        try:
            stat = item.stat()
        except OSError:
            continue
        digest.update(f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8", "replace"))
    return digest.hexdigest()


async def _note(project: str, **values) -> None:
    async with _state_lock:
        state = projects()
        state[project] = {**state.get(project, {}), **values}
        await asyncio.to_thread(_save, state)


async def index(paths: list[str], *, force: bool = False) -> dict:
    """indexer.run(), remembering the result for each project so that it stays up to date."""
    # Taken first: a file saved while indexing runs is then seen as a change next time.
    before = {path: await asyncio.to_thread(fingerprint, path) for path in paths}
    result = await indexer.run(paths, force=force)
    known = projects()
    for path, mark in before.items():
        name = path.strip("/")
        # Only whole projects: a single folder of one was a deliberate choice to index less.
        if mark is None or (name.count("/") != 1 and name not in known):
            continue
        if result["refused"] or result["errors"]:
            await _note(name, checked_at=time.time(), problem=result["reason"] or f"{result['errors']} chunks or files failed")
        else:
            await _note(name, fingerprint=mark, indexed_at=time.time(), checked_at=time.time(), problem="")
    return result


async def check_once() -> list[str]:
    """Index every listed project that changed. Returns the ones that were indexed."""
    done = []
    await asyncio.to_thread(keyword_index.sync_notes, config.OUTPUT_DIR / "records")
    for name, entry in projects().items():
        if inference.busy():
            log.debug("auto index waits: the engine is answering")
            break
        mark = await asyncio.to_thread(fingerprint, name)
        if mark is None or mark == entry.get("fingerprint"):
            await _note(name, checked_at=time.time())
            continue
        result = await index([name])
        log.info("auto index project=%s indexed=%d removed_files=%d refused=%s errors=%d",
                 name, result["indexed"], result.get("files_removed", 0), result["refused"], result["errors"])
        done.append(name)
    return done


async def run_forever() -> None:
    if config.AUTO_INDEX_MINUTES <= 0:
        return
    await asyncio.sleep(_START_DELAY_S)
    while True:
        try:
            if await supabase_vector.is_available():
                await notes.finish_all()
                await notes.expire()
                await check_once()
        except Exception as exc:   # one bad round must not end the loop
            log.warning("auto index failed: %s", exc)
        await asyncio.sleep(config.AUTO_INDEX_MINUTES * 60)
