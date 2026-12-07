#!/usr/bin/env bash
# Watch the health of your MARVIN jobs: every 45 s, run scripts/health.py on the login node and print each
# new problem once (a problem that goes away is forgotten, so it is reported again if it comes back).
# Use it as a long-running watcher (Claude: Monitor tool; re-arm it when it expires).
#   scripts/watch_health.sh [health.py options]     e.g.  scripts/watch_health.sh --include='interp|sat' --target 2
# (write --include=REGEX with '=' when REGEX starts with '-'). Jobs that had already failed when it starts are not reported.
# Also prints HEALTH_WATCH_BLIND when MARVIN cannot be reached for 3 polls (VPN down?).
set -u
HOST="${MARVIN_HOST:-marvin.hpc.uni-bonn.de}"
here="$(cd "$(dirname "$0")" && pwd)"
SEEN="$(mktemp "${TMPDIR:-/tmp}/nef-health-seen.XXXXXX")"
ssh_() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
until ssh_ 'mkdir -p ~/nef/tmp' && scp -q -o BatchMode=yes "$here/health.py" "$HOST:nef/tmp/health.py"; do
  echo "HEALTH_WATCH_BLIND: cannot copy health.py to MARVIN (VPN down?) $(date +%H:%M)"; sleep 60
done
q=""; for a in "$@"; do q="$q '${a//\'/\'\\\'\'}'"; done
fails=0; first=1
while true; do
  if ! out=$(ssh_ "python3 ~/nef/tmp/health.py$q" 2>/dev/null); then
    fails=$((fails+1))
    [ "$fails" -eq 3 ] && echo "HEALTH_WATCH_BLIND: cannot reach MARVIN for 3 polls (VPN down?) $(date +%H:%M)"
    sleep 45; continue
  fi
  fails=0; now=""
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    key="${line%%:*}"; now="$now"$'\n'"$key"
    grep -qxF "$key" "$SEEN" && continue
    echo "$key" >> "$SEEN"
    [ "$first" = 1 ] && [ "${key#JOB_}" != "$key" ] && continue  # old failures: note, don't report
    echo "$line"
  done <<< "$out"
  # forget HEALTH_ problems that are gone; keep JOB_ lines (a failed job stays failed)
  { grep -v '^HEALTH_' "$SEEN"; grep '^HEALTH_' "$SEEN" | while IFS= read -r k; do grep -qxF "$k" <<< "$now" && echo "$k"; done; } > "$SEEN.tmp"
  mv "$SEEN.tmp" "$SEEN"; first=0
  sleep 45
done
