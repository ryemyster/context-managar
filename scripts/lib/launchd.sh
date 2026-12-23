# Shared launchd helpers for the install scripts. Source, do not execute.

# launchd_reload <label> <plist>
#
# Replace a per-user LaunchAgent with the given plist and start it.
# `launchctl bootout` returns before launchd has finished tearing the old job
# down; a bootstrap inside that window fails with "5: Input/output error".
# Wait for the old job to disappear, then retry bootstrap briefly before
# falling back to the legacy `load` form.
launchd_reload() {
  local label="$1" plist="$2"
  local domain="gui/$(id -u)"
  local attempt

  launchctl bootout "${domain}/${label}" 2>/dev/null || true
  for attempt in $(seq 1 20); do
    launchctl print "${domain}/${label}" >/dev/null 2>&1 || break
    sleep 0.5
  done

  for attempt in 1 2 3 4; do
    if launchctl bootstrap "$domain" "$plist" 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  # Last try reports launchctl's own error before the legacy fallback.
  launchctl bootstrap "$domain" "$plist" || launchctl load "$plist"
}
