#!/bin/bash
# M-023 SHADOW run — launchd com.digant.m023.shadow (03:35 and 04:35 SGT, Tue-Sat = US Mon-Fri sessions).
# SHADOW — NOT FIT — no orders. Runs only code/score_shadow.py, whose ET guard keeps the slot inside 15:20-15:52 ET
# (03:35 SGT while the US is on EDT, 04:35 SGT on EST); the other slot logs "skip" and exits 0. Never runs Cockpit
# scripts: the only Cockpit code touched is its ntfy helper (python3 -m cockpit.notify) for one min-priority push.
# Kill switch: launchctl bootout gui/$(id -u)/com.digant.m023.shadow   ·   mute pushes: touch state/NO_NOTIFY
set -u
P="$(cd "$(dirname "$0")/.." && pwd)"
COCKPIT="$(cd "$P/../sp500-dashboard" && pwd)"
export PATH="/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
cd "$P" || exit 1
LOG="$P/state/shadow.log"
ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }
echo "[$(ts)] run_shadow start (pid $$) args: $*" >> "$LOG"
python3 -u code/score_shadow.py "$@" >> "$LOG" 2>&1
rc=$?
echo "[$(ts)] run_shadow exit $rc" >> "$LOG"
if [ $rc -eq 0 ] && [ ! -e "$P/state/NO_NOTIFY" ]; then
  MSG=$(python3 -c '
import json
s = json.load(open("state/shadow_last.json"))
if s.get("status") == "ok" and not s.get("dry_run"):
    print(s["date"] + " top-5: " + " ".join(f"{i}.{x}" for i, x in enumerate(s["top5"], 1)))
' 2>>"$LOG")
  if [ -n "$MSG" ]; then
    D="${MSG%% *}"
    MARK="$P/state/alert_sent_$D"
    if [ ! -e "$MARK" ]; then
      if ( cd "$COCKPIT" && python3 -m cockpit.notify send --title "M-023 SHADOW (not fit, no orders)" \
             --msg "M-023 SHADOW (not fit, no orders) $MSG" --priority min --tags chart ) >> "$LOG" 2>&1; then
        touch "$MARK"
        echo "[$(ts)] notify sent (min priority): $MSG" >> "$LOG"
      else
        echo "[$(ts)] notify NOT sent (non-fatal): $MSG" >> "$LOG"
      fi
    fi
  fi
fi
exit $rc
