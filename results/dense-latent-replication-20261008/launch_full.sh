#!/usr/bin/env bash
# Run on ubuntu@209.20.157.40 after the documented engineering gates pass.
set -euo pipefail
TASK_ROOT=/home/ubuntu/dense-latent-replication-20261008
export PYTHONPATH="$TASK_ROOT/source-v006/research"
export HF_HOME="$TASK_ROOT/cache"

"$TASK_ROOT/runtime/bin/python" - <<'PY'
import json
from pathlib import Path
from dense_latent_replication.train import validate_data

root = Path('/home/ubuntu/dense-latent-replication-20261008')
smoke = json.loads((root / 'campaign-engineering-six-v005/campaign-status.json').read_text())
assert smoke['phase'] == 'complete' and len(smoke['pairs']) == 6, smoke
assert json.loads((root / 'capacity-v004.json').read_text())['status'] == 'passed'
assert json.loads((root / 'data-v004-audit.json').read_text())['status'] == 'passed'
assert json.loads((root / 'models-scientific-copy-audit.json').read_text())['status'] == 'passed'
validate_data(root / 'data-v004', engineering=False)
PY

exec "$TASK_ROOT/runtime/bin/python" -u -m dense_latent_replication.campaign \
  --models "$TASK_ROOT/models-scientific.json" \
  --data "$TASK_ROOT/data-v004" \
  --output "$TASK_ROOT/campaign-full-v001" \
  --gpu-job "$TASK_ROOT/source-v006/research/paper_replication/gpu_job.py" \
  --gpu 3 --max-hours-per-pair 72 "$@"
