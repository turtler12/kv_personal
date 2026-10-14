#!/usr/bin/env bash
# Run only after the prior owned campaign has checkpointed and released GPU 3.
set -euo pipefail
LADDER_ROOT=/home/ubuntu/dense-ladder-20261008
ORIGINAL_ROOT=/home/ubuntu/dense-latent-replication-20261008
export PYTHONPATH="$LADDER_ROOT/source-v005/research:$LADDER_ROOT/source-v005:$ORIGINAL_ROOT/source-v006/research:$ORIGINAL_ROOT/source-v006"
export HF_HOME="$ORIGINAL_ROOT/cache"
export TOKENIZERS_PARALLELISM=false

exec 9>"$LADDER_ROOT/supervisor.lock"
flock -n 9
test -s "$LADDER_ROOT/models-complete.json"
test -s "$LADDER_ROOT/models.json"
set +e
"$ORIGINAL_ROOT/runtime/bin/python" "$ORIGINAL_ROOT/source-v006/research/paper_replication/gpu_job.py" \
  --gpus 3 --run-dir "$LADDER_ROOT/lease-pilot-v004" --max-hours 6 -- \
  "$ORIGINAL_ROOT/runtime/bin/python" -u -m dense_ladder.campaign \
  --root "$LADDER_ROOT/campaign-pilot-v004" --models "$LADDER_ROOT/models.json" \
  --data "$ORIGINAL_ROOT/data-v004"
LADDER_EXIT=$?
# GPU wrapper releases the lease before the original immutable campaign resumes.
nohup bash "$ORIGINAL_ROOT/launch_full.sh" --resume \
  > "$LADDER_ROOT/paper-resume-after-ladder.log" 2>&1 < /dev/null 9>&- &
PAPER_RESUME_PID=$!
"$ORIGINAL_ROOT/runtime/bin/python" - "$LADDER_ROOT" "$LADDER_EXIT" "$PAPER_RESUME_PID" <<'PY'
import json,sys,time
from pathlib import Path
Path(sys.argv[1], 'handoff-after-ladder.json').write_text(json.dumps(dict(
    ladder_exit_code=int(sys.argv[2]), paper_resume_pid=int(sys.argv[3]), time=time.time()), indent=2))
PY
exit "$LADDER_EXIT"
