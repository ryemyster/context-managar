#!/usr/bin/env bash
# Index code into the Supabase search table. Uses the embedding model only.
#
# Usage:
#   bash scripts/index.sh owner/repo                 # index one project
#   bash scripts/index.sh owner/repo preview         # show what would change, and the space it needs
#   bash scripts/index.sh "owner/a/src,owner/b" force   # several paths; force re-embeds every chunk
set -euo pipefail

PATHS_RAW="${1:?usage: bash scripts/index.sh owner/repo[,owner/other] [preview|force]}"
MODE="${2:-}"
BASE_URL="${CONTEXT_ENGINE_URL:-http://localhost:8088}"

BODY=$(python3 -c "import json,sys; print(json.dumps({'paths': sys.argv[1].split(','), 'force': sys.argv[2] == 'force', 'dry_run': sys.argv[2] == 'preview'}))" "$PATHS_RAW" "$MODE")

echo "Indexing $PATHS_RAW ${MODE:+($MODE)}"
curl -sS -X POST "$BASE_URL/index" -H "Content-Type: application/json" -d "$BODY" | python3 -m json.tool
