#!/usr/bin/env bash
# restore-archive.sh — load a file saved by purge-archive.sh back into the archive table
#
# Usage:  bash scripts/restore-archive.sh FILE.jsonl.gz                       # count only
#         bash scripts/restore-archive.sh FILE.jsonl.gz --match RUN_ID --apply  # restore one run
#
# Reads the connection from .env, like the installers. Computes the vectors again.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/lib/env.sh"

while IFS= read -r line || [[ -n "$line" ]]; do
  parsed="$(parse_dotenv_line "$line")" || continue
  export "${parsed?}"
done < "$ROOT/.env"

# A relative path means relative to where the caller is, not to context-engine.
if [[ -f "${1:-}" ]]; then
  set -- "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")" "${@:2}"
fi

cd "$ROOT/context-engine"
exec .venv/bin/python3 restore_archive.py "$@"
