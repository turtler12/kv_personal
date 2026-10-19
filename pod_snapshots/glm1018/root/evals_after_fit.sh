#!/bin/bash
# Waits for FIT_DONE in the autorestart log, then the mapped arm A->B@rc-0d2800dd76de on the first 200 items of each
# bench, with the natives' exact generation settings (sampling / seed from kvt.reason; ZebraLogic + DevEval-think:
# --retry-oob-from 4096 --max-new 8192; QuALITY-think: --max-new 4096), absorbed decode, batch 16. Then DevEval scoring.
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
until grep -q "FIT_DONE\|FIT_GAVE_UP" /root/logs/fit_autorestart.log 2>/dev/null; do sleep 60; done
grep -q FIT_DONE /root/logs/fit_autorestart.log || { echo "fit gave up; no evals"; exit 1; }
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_PREFILL_CHUNK=2048 KVT_GLM5_EFFORT=high KVT_REASON_ROOT=/root/kvt/reason
CFG=rc-0d2800dd76de
run() {  # bench, extra flags
  for attempt in 1 2 3; do    # kvt.reason resumes from its own result file
    date -u; echo "== $1 attempt $attempt"
    /opt/kv-venv5/bin/python -m kvt.reason --bench $1 --prefill glm4.7-flash --decode glm5.3 --arms --cfg $CFG \
       --examples 200 --batch 16 ${@:2} >> /root/logs/eval_$1.log 2>&1 && { echo "EVAL_OK $1"; return 0; }
    echo "EVAL_FAIL $1 attempt $attempt rc=$?"; sleep 30
  done
}
run zebralogic --retry-oob-from 4096 --max-new 8192
run quality_d50q10_think --max-new 4096
run deveval_think --retry-oob-from 4096 --max-new 8192
date -u; echo EVALS_DONE
