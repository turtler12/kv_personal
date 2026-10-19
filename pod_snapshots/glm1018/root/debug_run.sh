#!/bin/bash
# 1) map smoke at the default doc-len with synchronous CUDA errors (locate the illegal access), 2) parity
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7
date; CUDA_LAUNCH_BLOCKING=1 /opt/kv-venv5/bin/python tools/glm5_smoke.py map --source-device cuda:0 --out /root/glm5_smoke_map.json > /root/logs/smoke_map_dbg.log 2>&1
echo "MAP_RC=$?"; date
/opt/kv-venv5/bin/python tools/glm5_smoke.py parity --source-device cuda:0 --out /root/glm5_parity.jsonl > /root/logs/parity.log 2>&1
echo "PARITY_RC=$?"; date
