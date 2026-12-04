#!/bin/bash
# M-023 walk-forward launcher, run detached by launchd (nohup jobs died twice in M-022):
#   launchctl submit -l com.digant.m023.wf -o "$P/state/wf.log" -e "$P/state/wf.log" -- /bin/bash "$P/code/run_wf.sh"
# The harness checkpoints per fold (results/preds/fold_<year>.parquet + state/folds/fold_<year>.json) and skips finished
# folds, so a relaunch resumes. Poll: tail state/wf.log; ls results/preds; marker state/WF_DONE.
P="$(cd "$(dirname "$0")/.." && pwd)"
cd "$P" || exit 1
export PYTHONWARNINGS=ignore HOME="${HOME:-/Users/$(id -un)}" OMP_NUM_THREADS=6
export PATH=/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
PY=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3
echo "=== M-023 walk-forward start $(date '+%F %T') pid $$ ==="
if [ ! -f "$P/state/DATASET_DONE" ]; then
  echo "state/DATASET_DONE missing - not running"
elif [ -f "$P/state/WF_DONE" ]; then
  echo "state/WF_DONE exists - nothing to do"
else
  "$PY" -u "$P/code/wf_m023.py" || echo "FAILED rc=$? $(date '+%F %T')"
fi
echo "=== M-023 walk-forward end $(date '+%F %T') ==="
launchctl remove com.digant.m023.wf
