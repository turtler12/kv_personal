#!/bin/bash
# fidelity control (re-run on 4857b021): hosted GLM-5.3 native, first 50 QuALITY-think rows, separate reason root
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_PREFILL_CHUNK=1024 KVT_GLM5_EFFORT=high
date; git log --oneline -1
KVT_REASON_ROOT=/root/kvt/reason_hosted /opt/kv-venv5/bin/python -m kvt.reason --bench quality_d50q10_think \
   --prefill glm4.7-flash --decode glm5.3 --arms B --examples 50 --batch 16 > /root/logs/control_quality2.log 2>&1
echo "CONTROL2_RC=$?"; date
