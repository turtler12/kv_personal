#!/bin/bash
# (1) fidelity control: hosted GLM-5.3 native on the first 50 QuALITY-think rows (separate reason root; API rows untouched)
# (2) the generic map fit (/root/fit_glm5.sh)
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_PREFILL_CHUNK=1024 KVT_GLM5_EFFORT=high
date; KVT_REASON_ROOT=/root/kvt/reason_hosted /opt/kv-venv5/bin/python -m kvt.reason --bench quality_d50q10_think \
   --prefill glm4.7-flash --decode glm5.3 --arms B --examples 50 --batch 25 > /root/logs/control_quality.log 2>&1
echo "CONTROL_RC=$?"; date
bash /root/fit_glm5.sh
