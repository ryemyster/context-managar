"""
indexer.py — keeps the search table in step with the files on disk (/index).

Plans first, then acts:
  1. read every file under the requested paths and hash its chunks
  2. compare with what is stored, and work out how much space the new rows need
  3. stop if that would take the database past MAX_DB_SHARE of its limit
  4. store the changed files, and move rows of deleted files to the archive

Rows are only retired for files that are really gone: the requested folder and the
project folder must both exist, so a wrong path or an unmounted disk removes nothing.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import config, keyword_index, supabase_vector
from .logger import log
from .repo_reader import is_secret_name, read_file, rel_path, safe_resolve, walk_repo
from .utils import chunk_text

MAX_DB_SHARE = 0.8              # the dashboard starts warning here too
DEFAULT_ROW_BYTES = 5_000       # a chunk, its vector and the search index; used until sizes are known
# Git worktrees kept inside a repository are copies of it. Scans and searches may still
# look inside one; indexing them would store the same code once per copy.
WORKTREE_DIRS = ("/.claude/worktrees/", "/.worktrees/")
# Longer JSON files are data (test fixtures, lock files). They took half of one project's
# rows and don't help anyone find code.
MAX_JSON_CHARS = 20_000
LISTED = 50                     # most file names returned per list

_lock = asyncio.Lock()          # two runs could each pass the space check and together exceed it


@dataclass
class Plan:
    files: int = 0
    changed: dict[str, list[str]] = field(default_factory=dict)   # path -> its chunks
    new_rows: int = 0
    unchanged_rows: int = 0
    unreadable: list[str] = field(default_factory=list)
    cut_short: list[str] = field(default_factory=list)            # larger than MAX_FILE_BYTES
    data_files: list[str] = field(default_factory=list)           # JSON longer than MAX_JSON_CHARS
    gone: dict[str, list[str]] = field(default_factory=dict)      # deleted, data or secret file -> its row ids
    bad_paths: list[str] = field(default_factory=list)
    contents: dict[str, dict[str, list[str]]] = field(default_factory=dict)   # requested folder -> file -> chunks


def _is_gone(path: str) -> bool:
    """True only when the file is certainly not there. No permission is not the same as gone."""
    parts = Path(path).parts
    if "://" in path or path.startswith("/") or len(parts) < 3 or ".." in parts:
        return False
    if not (config.REPO_ROOT / parts[0] / parts[1]).is_dir():
        return False   # the whole project is missing; more likely moved or not mounted than deleted
    try:
        os.lstat(config.REPO_ROOT / path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def _read_files(base: Path, plan: Plan) -> dict[str, list[str]]:
    chunks: dict[str, list[str]] = {}
    for item in walk_repo(base):
        path = rel_path(item)
        if any(part in path for part in WORKTREE_DIRS):
            continue
        content = read_file(item)
        if not content.strip():
            if item.stat().st_size:
                plan.unreadable.append(path)
            continue
        if item.suffix == ".json" and len(content) > MAX_JSON_CHARS:
            plan.data_files.append(path)
            continue
        if len(content) >= config.MAX_FILE_BYTES:
            plan.cut_short.append(path)
        chunks[path] = chunk_text(content, chunk_size=500, overlap=50)
    return chunks


async def make_plan(paths: list[str], force: bool) -> Plan | None:
    """What an index of these paths would do, or None when the stored rows can't be read."""
    plan = Plan()
    seen: set[str] = set()
    for requested in paths:
        try:
            base = safe_resolve(requested) if requested and requested != "." else config.REPO_ROOT
        except Exception:
            plan.bad_paths.append(requested)
            continue
        if not base.exists():
            plan.bad_paths.append(requested)
            continue
        prefix = "" if base == config.REPO_ROOT else rel_path(base)
        stored = await supabase_vector.stored_rows(prefix)
        if stored is None:
            return None
        files = await asyncio.to_thread(_read_files, base, plan)
        plan.contents[prefix] = files
        for path, chunks in files.items():
            if path in seen:
                continue
            seen.add(path)
            plan.files += 1
            wanted = {supabase_vector.chunk_hash(path, chunk) for chunk in chunks if chunk.strip()}
            have = set(stored.get(path, {}))
            plan.new_rows += len(wanted - have)
            plan.unchanged_rows += len(wanted & have)
            if force or wanted != have:
                plan.changed[path] = chunks
        data_files = set(plan.data_files)
        plan.gone.update({
            path: list(rows.values()) for path, rows in stored.items()
            if path in data_files or is_secret_name(Path(path).name) or (path not in files and _is_gone(path))
        })
    return plan


async def _space(plan: Plan) -> dict:
    """Bytes the plan needs, and bytes free before MAX_DB_SHARE of the limit. None = not known."""
    sizes = await supabase_vector.search_table_size()
    row_bytes = sizes["bytes"] / sizes["rows"] if sizes and sizes["rows"] else DEFAULT_ROW_BYTES
    limit = config.SUPABASE_DB_LIMIT_MB * 1024 * 1024
    free = round(limit * MAX_DB_SHARE - sizes["database_bytes"]) if sizes and limit else None
    needed = round(plan.new_rows * row_bytes)
    return {"needed_bytes": needed, "free_bytes": free, "fits": free is None or needed <= max(free, 0) or not plan.new_rows}


def _mb(size: int) -> str:
    return f"{size / 1024 / 1024:.0f} MB"


async def run(paths: list[str], *, force: bool = False, dry_run: bool = False) -> dict:
    async with _lock:
        plan = await make_plan(paths, force)
        if plan is None:
            return {"indexed": 0, "skipped": 0, "errors": 1, "refused": True,
                    "reason": "the stored rows could not be read; nothing was changed"}
        space = await _space(plan)
        result = {
            "indexed": 0,
            "skipped": plan.unchanged_rows,
            "errors": len(plan.bad_paths),
            "files": plan.files,
            "files_changed": len(plan.changed),
            "files_removed": len(plan.gone),
            "removed_files": sorted(plan.gone)[:LISTED],
            "unreadable_files": plan.unreadable[:LISTED],
            "cut_short_files": plan.cut_short[:LISTED],
            "data_files_skipped": len(set(plan.data_files)),
            "data_files": sorted(set(plan.data_files))[:LISTED],
            "missing_paths": plan.bad_paths,
            "new_chunks": plan.new_rows,
            "needed_bytes": space["needed_bytes"],
            "free_bytes": space["free_bytes"],
            "dry_run": dry_run,
            "refused": not space["fits"],
            "reason": "",
        }
        if not space["fits"]:
            result["reason"] = (
                f"needs about {_mb(space['needed_bytes'])} but only {_mb(max(0, space['free_bytes']))} is free before the "
                f"database is {MAX_DB_SHARE:.0%} full; nothing was changed. Index fewer paths, purge the archive, "
                "or raise SUPABASE_DB_LIMIT_MB if the plan allows more."
            )
        if dry_run or result["refused"]:
            return result

        skipped = 0
        for path, chunks in plan.changed.items():
            done, known, failed = await supabase_vector.index_chunks(path, chunks, force=force, prune=True)
            result["indexed"] += done
            skipped += known
            result["errors"] += failed
        for path, ids in plan.gone.items():
            if not await supabase_vector.retire_rows(ids):
                result["errors"] += 1
                result["removed_files"] = [name for name in result["removed_files"] if name != path]
                result["files_removed"] -= 1
        for prefix, files in plan.contents.items():
            try:
                await asyncio.to_thread(keyword_index.sync, prefix, files)
            except Exception as exc:   # search by meaning still works without it
                log.warning("keyword index not updated for %s: %s", prefix or "everything", exc)
                result["errors"] += 1
        if force:
            result["skipped"] = skipped
        log.info("index done files=%d changed=%d indexed=%d removed_files=%d errors=%d",
                 plan.files, len(plan.changed), result["indexed"], result["files_removed"], result["errors"])
        return result
