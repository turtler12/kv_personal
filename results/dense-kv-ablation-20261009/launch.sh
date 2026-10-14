#!/usr/bin/env bash
# Launch after the verified owned campaign has saved progress and released GPU 3.
set -euo pipefail
ROOT=/home/ubuntu/dense-kv-ablation-20261009
LADDER=/home/ubuntu/dense-ladder-20261008
ORIGINAL=/home/ubuntu/dense-latent-replication-20261008
export PYTHONPATH="$LADDER/source-v005/research:$LADDER/source-v005:$ORIGINAL/source-v006/research:$ORIGINAL/source-v006"
export HF_HOME="$ORIGINAL/cache"
export TOKENIZERS_PARALLELISM=false
exec 9>"$ROOT/supervisor.lock"
flock -n 9
resume_original() {
  DIAGNOSTIC_EXIT=$?
  trap - EXIT
  nohup bash "$ORIGINAL/launch_full.sh" --resume \
    > "$ROOT/paper-resume.log" 2>&1 < /dev/null 9>&- &
  PAPER_PID=$!
  "$ORIGINAL/runtime/bin/python" - "$ROOT" "$DIAGNOSTIC_EXIT" "$PAPER_PID" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1], 'handoff.json').write_text(json.dumps(dict(
    diagnostic_exit_code=int(sys.argv[2]), paper_resume_pid=int(sys.argv[3]),
    time=time.time()), indent=2))
PY
  exit "$DIAGNOSTIC_EXIT"
}
trap resume_original EXIT
"$ORIGINAL/runtime/bin/python" "$ORIGINAL/source-v006/research/paper_replication/gpu_job.py" \
  --gpus 3 --run-dir "$ROOT/lease-v003" --max-hours 2 -- \
  "$ORIGINAL/runtime/bin/python" -u "$ROOT/source-v003/dense_kv_ablation.py" \
  --pilot "$LADDER/campaign-pilot-v004" --models "$LADDER/models.json" \
  --output "$ROOT/run-v003"
