#!/bin/bash
# M-023 v2 challenger walk-forward launcher (LANE_FEAT), run detached by launchd:
#   launchctl submit -l com.digant.m023.wfv2 -o "$P/state/wf_v2.log" -e "$P/state/wf_v2.log" -- /bin/bash "$P/code/run_wf_v2.sh"
# code/wf_v2.py checkpoints every (fold, config) pair under state/folds_v2/ and skips finished ones, so a relaunch resumes.
# Poll: tail state/wf_v2.log; ls state/folds_v2 | wc -l; marker state/WF_V2_DONE.
P="$(cd "$(dirname "$0")/.." && pwd)"
cd "$P" || exit 1
export PYTHONWARNINGS=ignore HOME="${HOME:-/Users/$(id -un)}" OMP_NUM_THREADS=6
export PATH=/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
PY=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3
echo "=== M-023 v2 walk-forward start $(date '+%F %T') pid $$ ==="
if [ ! -f "$P/state/DATASET_V2_DONE" ] || [ ! -f "$P/data/wf_v2_cols.f32" ] || [ ! -f "$P/results/feature_audit.json" ]; then
  echo "prerequisite missing (state/DATASET_V2_DONE, data/wf_v2_cols.f32, results/feature_audit.json) - not running"
elif [ -f "$P/state/WF_V2_DONE" ]; then
  echo "state/WF_V2_DONE exists - nothing to do"
else
  /usr/bin/caffeinate -i "$PY" -u "$P/code/wf_v2.py" || echo "FAILED rc=$? $(date '+%F %T')"   # -i: no idle sleep while it runs
fi
echo "=== M-023 v2 walk-forward end $(date '+%F %T') ==="
launchctl remove com.digant.m023.wfv2
