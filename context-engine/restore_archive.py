#!/usr/bin/env python3
"""
restore_archive.py — load a file saved by purge_archive.py back into the archive table.

Run it through scripts/restore-archive.sh, which loads the connection settings.
Without --apply it only counts. The file holds the text but not the vectors, so they
are computed again with the local embedding model. Rows already in the table are
skipped, so an interrupted restore can simply be run again.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import sys
from pathlib import Path

import httpx

from app import config
from app.indexer import DEFAULT_ROW_BYTES, MAX_DB_SHARE
from app.inference import inference
from app.supabase_vector import _headers, get_client, search_table_size

BATCH = 32
LOOKUP = 100
COLUMNS = ("path", "chunk", "chunk_hash", "metadata", "created_at")


def read_rows(source: Path, match: str) -> list[dict]:
    with gzip.open(source, "rt", encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    for row in rows:
        if not all(row.get(name) for name in ("path", "chunk", "chunk_hash")):
            raise ValueError("this is not a file saved by purge-archive.sh")
    return [row for row in rows if match in row["path"]]


async def missing_rows(client: httpx.AsyncClient, rows: list[dict]) -> list[dict]:
    """The rows whose text is not in the table."""
    present: set[str] = set()
    for start in range(0, len(rows), LOOKUP):
        hashes = ",".join(row["chunk_hash"] for row in rows[start:start + LOOKUP])
        response = await client.get(f"/rest/v1/{config.SUPABASE_ARCHIVE_TABLE}",
                                    params={"select": "chunk_hash", "chunk_hash": f"in.({hashes})"}, headers=_headers())
        response.raise_for_status()
        present.update(row["chunk_hash"] for row in response.json())
    return [row for row in rows if row["chunk_hash"] not in present]


async def restore(source: Path, match: str, apply: bool) -> int:
    client = get_client()
    if client is None:
        print("Supabase is not configured.")
        return 1
    rows = read_rows(source, match)
    waiting = await missing_rows(client, rows)
    sizes = await search_table_size()
    needed = len(waiting) * DEFAULT_ROW_BYTES
    limit = config.SUPABASE_DB_LIMIT_MB * 1024 * 1024 * MAX_DB_SHARE
    print(f"File:             {source.name}\nMatching rows:    {len(rows):,}\nNot in the table: {len(waiting):,}\n"
          f"Space needed:     about {needed / 1048576:.0f} MB")
    if not waiting:
        return 0
    if sizes and config.SUPABASE_DB_LIMIT_MB and sizes["database_bytes"] + needed > limit:
        print(f"That would fill the database past {MAX_DB_SHARE:.0%} of its limit. Nothing was changed. Use --match to restore less.")
        return 1
    if not apply:
        print("Nothing was changed. Add --apply to restore them.")
        return 0
    done = 0
    for start in range(0, len(waiting), BATCH):
        batch = waiting[start:start + BATCH]
        vectors = await inference.embed_batch([f"{row['path']}\n{row['chunk']}" for row in batch])
        if vectors is None:
            print(f"\nThe embedding model did not answer. Restored {done:,}; run this again to continue.")
            return 1
        response = await client.post(
            f"/rest/v1/{config.SUPABASE_ARCHIVE_TABLE}", params={"on_conflict": "chunk_hash"},
            headers={**_headers(), "Prefer": "resolution=ignore-duplicates,return=minimal"},
            json=[{**{name: row[name] for name in COLUMNS if row.get(name) is not None}, "embedding": vector}
                  for row, vector in zip(batch, vectors)],
        )
        response.raise_for_status()
        done += len(batch)
        print(f"\r  restored {done:,} of {len(waiting):,}", end="", flush=True)
    print("\nDone.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Load rows saved by purge-archive.sh back into the archive.")
    parser.add_argument("file", type=Path, help="the .jsonl.gz file, in the backups folder next to artifacts")
    parser.add_argument("--match", default="", metavar="TEXT", help="only rows whose path contains this, such as a run id")
    parser.add_argument("--apply", action="store_true", help="write the rows; without it they are only counted")
    args = parser.parse_args()
    try:
        return asyncio.run(restore(args.file, args.match, args.apply))
    except (OSError, ValueError) as exc:
        print(f"Could not read the file: {exc}")
        return 1
    except httpx.HTTPError as exc:
        print(f"\nSupabase request failed: {exc}\nRun this again to continue.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
