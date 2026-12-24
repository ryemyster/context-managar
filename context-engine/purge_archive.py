#!/usr/bin/env python3
"""
purge_archive.py — clear throwaway rows from the Supabase archive table.

Run it through scripts/purge-archive.sh, which loads the connection settings.
Without --apply it only counts. With --apply it saves the rows to a file on this
machine, asks for confirmation, and then deletes them.

Only the kinds in app/archive_policy.py can be removed: agent runs, diff reviews,
and saved searches and reports. Curated notes, issue audits, project files, runs
marked "keep" and anything unrecognized are kept, whatever their age. The table that searches use is
never touched.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import httpx

from app import config
from app.archive_policy import NOT_KEPT, THROWAWAY, kind_of, path_filter
from app.supabase_vector import _headers, _total, count_rows, days_ago, get_client

MIN_DAYS = 7
DEFAULT_DAYS = 30
PAGE = 500
DELETE_BATCH = 100
# The vectors are left out: they are most of the size, and can be computed from the text.
SAVED_COLUMNS = "id,path,chunk,chunk_hash,metadata,created_at,archived_at"


async def save_older(client: httpx.AsyncClient, cutoff: str, target: Path) -> list[str]:
    """Write every matching row to target and return their ids."""
    ids: list[str] = []
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8") as out:
        while True:
            params = {"select": SAVED_COLUMNS, "or": path_filter(), "created_at": f"lt.{cutoff}", **NOT_KEPT, "order": "id", "limit": str(PAGE)}
            if ids:
                params["id"] = f"gt.{ids[-1]}"
            response = await client.get(f"/rest/v1/{config.SUPABASE_ARCHIVE_TABLE}", params=params, headers=_headers())
            response.raise_for_status()
            rows = response.json()
            for row in rows:
                # The filter already excludes these; check again before anything is deleted.
                if kind_of(row["path"]) is None:
                    raise ValueError(f"refusing to purge a row that must be kept: {row['path']}")
                out.write(json.dumps(row) + "\n")
                ids.append(row["id"])
            if len(rows) < PAGE:
                return ids


async def delete_rows(client: httpx.AsyncClient, ids: list[str]) -> int:
    """Delete exactly the saved rows, in batches short enough for the API's time limit."""
    deleted = 0
    for start in range(0, len(ids), DELETE_BATCH):
        batch = ids[start:start + DELETE_BATCH]
        response = await client.delete(
            f"/rest/v1/{config.SUPABASE_ARCHIVE_TABLE}", params={"id": f"in.({','.join(batch)})"},
            headers={**_headers(), "Prefer": "return=minimal,count=exact"},
        )
        response.raise_for_status()
        deleted += _total(response) or 0
        print(f"\r  deleted {deleted:,} of {len(ids):,}", end="", flush=True)
    print()
    return deleted


async def purge(days: int, apply: bool, backup_dir: Path, ask=input) -> int:
    client = get_client()
    if client is None:
        print("Supabase is not configured.")
        return 1
    if config.SUPABASE_ARCHIVE_TABLE == config.SUPABASE_VECTOR_TABLE:
        print("The archive table is the same as the search table. Refusing to delete from it.")
        return 1
    cutoff, table = days_ago(days), config.SUPABASE_ARCHIVE_TABLE
    print(f"Database: {config.SUPABASE_URL}\nTable:    {table}\nThrowaway rows more than {days} days old:")
    found = 0
    for kind in THROWAWAY:
        rows = await count_rows(client, table, **{"or": path_filter((kind,)), "created_at": f"lt.{cutoff}", **NOT_KEPT})
        print(f"  {kind:<22}{rows:>8,}")
        found += rows
    everything = await count_rows(client, table)
    print(f"  {'Total to remove':<22}{found:>8,}\nStaying in the table:   {everything - found:>8,}")
    if not found:
        return 0
    if not apply:
        print("Nothing was changed. Add --apply to save these rows to a file and delete them.")
        return 0

    target = backup_dir / f"{config.SUPABASE_ARCHIVE_TABLE}-older-than-{days}d-{datetime.now():%Y%m%d-%H%M%S}.jsonl.gz"
    print("Saving them first...")
    ids = await save_older(client, cutoff, target)
    with gzip.open(target, "rt", encoding="utf-8") as saved:
        lines = sum(1 for _ in saved)
    if not ids or lines != len(ids) or len(ids) < found:
        print(f"The saved file has {lines:,} rows but {found:,} were expected. Nothing was deleted.")
        return 1
    print(f"Saved {lines:,} rows to {target}")
    if ask(f'Type "delete {len(ids)}" to delete them from the database: ').strip() != f"delete {len(ids)}":
        print("Nothing was deleted.")
        return 1
    deleted = await delete_rows(client, ids)
    print(f"Deleted {deleted:,} rows. The agent no longer remembers those runs.")
    print(
        "The database size will not drop yet: Postgres keeps the space for new rows.\n"
        "To give it back, run this in the Supabase SQL editor (it locks the table while it runs):\n"
        f"  vacuum full public.{config.SUPABASE_ARCHIVE_TABLE};"
    )
    return 0 if deleted == len(ids) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Clear throwaway rows from the archive: agent runs, diff reviews, saved searches.")
    parser.add_argument("--older-than", type=int, default=DEFAULT_DAYS, metavar="DAYS",
                        help=f"age in days, at least {MIN_DAYS} (default {DEFAULT_DAYS})")
    parser.add_argument("--apply", action="store_true", help="save the rows to a file, then delete them")
    args = parser.parse_args()
    if args.older_than < MIN_DAYS:
        parser.error(f"--older-than must be at least {MIN_DAYS}")
    backup_dir = config.OUTPUT_DIR.parent / "backups"
    try:
        return asyncio.run(purge(args.older_than, args.apply, backup_dir))
    except ValueError as exc:
        print(f"\n{exc}\nNothing was deleted.")
        return 1
    except httpx.HTTPError as exc:
        print(f"\nSupabase request failed: {exc}\nRows already deleted are in the saved file.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
