#!/bin/bash
# 1015 builder 2: code-version check. Re-fit an OLD task map's run config under HEAD into a SCRATCH store (local
# KVT_MAPPER_ROOT / KVT_RUNCONFIG_ROOT / resume root; the live store is never written), stop it right after its
# early-stopping check at step 5, and print the new val-KL curve next to the one recorded in the stored mapper.
#   bash tools/b2_repro_es.sh rc-90962817986b sweeps/1013_task_deveval_kvlingo.json [STOP_STEP=5]
set -u
RC=$1; CFG=$2; STOP=${3:-5}
R=/root/b2/repro/$RC
mkdir -p $R
cd "$(dirname "$0")/.."
PY=/opt/kv-venv/bin/python
echo "== recorded curve of $RC (live store, read only)"
$PY - "$RC" <<'EOF'
import json, sys
from kvt import store
from kvt.evaluate_benchmark import _LAMBDA, _STANDARDIZE
from kvt.mapper import load_mapper_artifact
from kvt.reason import resolve_cfg
method, _p, spec = resolve_cfg(sys.argv[1])
rec = store.find("1.7B", "8B", lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                 calib_key=spec.key(), method=method, k=None)
art = load_mapper_artifact(rec.path, device="cpu")
curve = json.loads(art.metadata["distill_es_curve"])
print("recorded:", {k: round(float(v), 4) for k, v in list(curve.items())[:4]})
EOF
echo "== refit under HEAD ($(git rev-parse --short HEAD)) into $R, stop after the step-$STOP check"
export KVT_MAPPER_ROOT=$R/mappers KVT_RUNCONFIG_ROOT=$R/runconfigs KVT_RESUME_ROOT=$R/resume KVT_RESUME=off
setsid $PY -m kvt --device cuda:0 learn --prefill 1.7B --decode 8B --run-config "$CFG" --fit-device cuda:0 \
  > $R/learn.log 2>&1 &
PID=$!
until grep -q "check step $STOP " $R/learn.log 2>/dev/null || ! kill -0 $PID 2>/dev/null; do sleep 15; done
kill -9 -- -$PID 2>/dev/null
grep "val trace KL" $R/learn.log | head -3
