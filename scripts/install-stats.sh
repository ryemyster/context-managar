#!/usr/bin/env bash
# install-stats.sh — install the stats dashboard as a native launchd service
#
# Usage:     bash scripts/install-stats.sh
# Uninstall: bash scripts/install-stats.sh --uninstall
#
# Serves http://127.0.0.1:9333 (STATS_HOST/STATS_PORT). Reuses the REST
# service venv — run scripts/install-native.sh first. Env vars are baked into
# the plist from .env at install time; re-run after editing .env.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$ROOT/scripts/lib/env.sh"
source "$ROOT/scripts/lib/launchd.sh"

PLIST_LABEL="life.ascendvent.context-engine-stats"
PLIST_PATH="$HOME/Library/LaunchAgents/${PLIST_LABEL}.plist"
LOG_FILE="$HOME/Library/Logs/context-engine-stats.log"
VENV="$ROOT/context-engine/.venv"

# ── uninstall ──────────────────────────────────────────────────────────────────
if [[ "${1:-}" == "--uninstall" ]]; then
  echo "── uninstalling context-engine stats dashboard ─────────"
  launchctl bootout "gui/$(id -u)/${PLIST_LABEL}" 2>/dev/null && echo "✓ unloaded" || echo "  (was not loaded)"
  rm -f "$PLIST_PATH" && echo "✓ plist removed"
  echo "  metrics history and logs left in place. Remove manually if wanted:"
  echo "    rm -f $LOG_FILE"
  echo "    and the metrics folder beside OUTPUT_DIR (METRICS_DB_PATH)"
  exit 0
fi

echo "── context-engine stats dashboard install ──────────────"

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "✗ venv not found at $VENV — run: bash scripts/install-native.sh"
  exit 1
fi
if [[ ! -f "$ROOT/.env" ]]; then
  echo "✗ .env not found — run: bash scripts/install-native.sh"
  exit 1
fi

# ── env — same parser and REPO_ROOT default as the REST installer ─────────────
env_xml=""
has_repo_root=0
STATS_HOST="127.0.0.1"
STATS_PORT="9333"
while IFS= read -r line || [[ -n "$line" ]]; do
  parsed="$(parse_dotenv_line "$line")" || continue
  key="${parsed%%=*}"
  val="${parsed#*=}"
  [[ "$val" == "your-"* ]] && continue
  case "$key" in
    REPO_ROOT)
      has_repo_root=1
      [[ "$val" == "/repo" ]] && val="$HOME/Repos"
      ;;
    STATS_HOST) STATS_HOST="$val" ;;
    STATS_PORT) STATS_PORT="$val" ;;
  esac
  env_xml+="    <key>${key}</key>"$'\n'
  env_xml+="    <string>${val}</string>"$'\n'
done < "$ROOT/.env"
if [[ "$has_repo_root" -eq 0 ]]; then
  env_xml+="    <key>REPO_ROOT</key>"$'\n'
  env_xml+="    <string>${HOME}/Repos</string>"$'\n'
fi
echo "✓ environment loaded from .env"

if [[ "$STATS_HOST" != "127.0.0.1" && "$STATS_HOST" != "localhost" ]]; then
  echo "  ⚠  STATS_HOST=$STATS_HOST exposes the dashboard beyond this machine. It will not start"
  echo "     without STATS_PASSWORD, and it needs TLS in front of it."
fi

mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PLIST_PATH")"

cat > "$PLIST_PATH" << PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${PLIST_LABEL}</string>

  <key>ProgramArguments</key>
  <array>
    <string>${VENV}/bin/python</string>
    <string>stats_server.py</string>
  </array>

  <key>WorkingDirectory</key>
  <string>${ROOT}/context-engine</string>

  <key>EnvironmentVariables</key>
  <dict>
${env_xml}  </dict>

  <key>StandardOutPath</key>
  <string>${LOG_FILE}</string>

  <key>StandardErrorPath</key>
  <string>${LOG_FILE}</string>

  <key>KeepAlive</key>
  <true/>

  <key>RunAtLoad</key>
  <true/>

  <key>ThrottleInterval</key>
  <integer>10</integer>
</dict>
</plist>
PLIST

plutil -lint "$PLIST_PATH" >/dev/null
echo "✓ plist written: $PLIST_PATH"

launchd_reload "$PLIST_LABEL" "$PLIST_PATH"
echo "✓ service loaded"

echo "→ waiting for dashboard (up to 20s)..."
for i in $(seq 1 20); do
  if curl -sf "http://${STATS_HOST}:${STATS_PORT}/api/overview" > /dev/null 2>&1; then
    echo "✓ dashboard is up at http://${STATS_HOST}:${STATS_PORT}"
    break
  fi
  if [[ $i -eq 20 ]]; then
    echo "✗ timed out — check logs:"
    echo "    tail -f $LOG_FILE"
    exit 1
  fi
  sleep 1
done

echo ""
echo "── done ────────────────────────────────────────────────"
echo "  Dashboard: http://localhost:${STATS_PORT}"
echo "  Logs:      tail -f $LOG_FILE"
echo "  Restart:   launchctl kickstart -k gui/$(id -u)/${PLIST_LABEL}"
echo "  Uninstall: bash scripts/install-stats.sh --uninstall"
echo ""
echo "  REST and MCP write latency samples only after they restart with this"
echo "  code: bash scripts/install-native.sh && bash scripts/install-mcp.sh"
echo "────────────────────────────────────────────────────────"
