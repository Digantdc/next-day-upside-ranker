#!/bin/bash
# M-023 SHADOW settlement + monitor — launchd com.digant.m023.settle (07:45 SGT Tue-Sat, after the Cockpit close job).
# SHADOW — NOT FIT — no orders: paper fills at official prints only. Runs only code/settle_shadow.py (+ the monthly
# report for the previous month on the first run after it ends). A monitor verdict change sends one min-priority push
# through the Cockpit's ntfy helper. Kill switch: launchctl bootout gui/$(id -u)/com.digant.m023.settle
set -u
P="$(cd "$(dirname "$0")/.." && pwd)"
COCKPIT="$(cd "$P/../sp500-dashboard" && pwd)"
export PATH="/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
cd "$P" || exit 1
LOG="$P/state/settle.log"
ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }
echo "[$(ts)] run_settle start (pid $$) args: $*" >> "$LOG"
python3 -u code/settle_shadow.py "$@" >> "$LOG" 2>&1
rc=$?
echo "[$(ts)] run_settle exit $rc" >> "$LOG"
# monthly report for the previous month, once, when settled sessions exist for it
PREV=$(date -v-1m +%Y-%m)
if [ $rc -eq 0 ] && [ ! -e "$P/docs/MON_M-023_$PREV.md" ]; then
  HAS=$(python3 -c "
import os, pandas as pd
p = 'results/shadow/daily.parquet'
print(int(os.path.exists(p) and (pd.read_parquet(p).date.dt.strftime('%Y-%m') == '$PREV').any()))" 2>>"$LOG")
  if [ "$HAS" = "1" ]; then
    python3 -u code/settle_shadow.py --month "$PREV" >> "$LOG" 2>&1 || echo "[$(ts)] monthly report failed" >> "$LOG"
  fi
fi
# one push when the monitor verdict changes (min priority; GREEN/AMBER/RED is operational status, rating stays NOT FIT)
if [ $rc -eq 0 ] && [ ! -e "$P/state/NO_NOTIFY" ] && [ -e "$P/results/shadow/latest.json" ]; then
  V=$(python3 -c 'import json; m = json.load(open("results/shadow/latest.json")); print(m["verdict"] + "|" + "; ".join(m["reasons"])[:300])' 2>>"$LOG")
  NOW="${V%%|*}"
  LAST=$(cat "$P/state/settle_last_verdict" 2>/dev/null || echo "none")
  if [ -n "$NOW" ] && [ "$NOW" != "$LAST" ]; then
    if [ "$LAST" != "none" ]; then
      ( cd "$COCKPIT" && python3 -m cockpit.notify send --title "M-023 SHADOW monitor: $LAST -> $NOW" \
          --msg "M-023 SHADOW (not fit, no orders) monitor $LAST -> $NOW: ${V#*|}" --priority min --tags chart ) >> "$LOG" 2>&1 \
        || echo "[$(ts)] notify NOT sent (non-fatal)" >> "$LOG"
    fi
    echo "$NOW" > "$P/state/settle_last_verdict"
  fi
fi
exit $rc
