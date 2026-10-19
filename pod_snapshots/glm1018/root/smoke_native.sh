#!/bin/bash
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7
date; /opt/kv-venv5/bin/python tools/glm5_smoke.py native --source-device cuda:0 --out /root/glm5_smoke_native.jsonl
echo "SMOKE_RC=$?"; date
