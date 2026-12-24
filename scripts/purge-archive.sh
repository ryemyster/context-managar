#!/usr/bin/env bash
# purge-archive.sh — clear throwaway rows from the Supabase archive table
#
# Usage:  bash scripts/purge-archive.sh                            # count only, over 30 days old
#         bash scripts/purge-archive.sh --older-than 90 --apply    # save to a file, confirm, delete
#
# Reads the connection from .env, like the installers. Removes only
# agent runs, diff reviews and saved searches (app/archive_policy.py); keeps notes and project files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/env.sh"

while IFS= read -r line || [[ -n "$line" ]]; do
  parsed="$(parse_dotenv_line "$line")" || continue
  export "${parsed?}"
done < "$ROOT/.env"

cd "$ROOT/context-engine"
exec .venv/bin/python3 purge_archive.py "$@"
