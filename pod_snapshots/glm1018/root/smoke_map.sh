#!/bin/bash
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7
date; /opt/kv-venv5/bin/python tools/glm5_smoke.py map --source-device cuda:0 --doc-len 8192 --cont 1024 --out /root/glm5_smoke_map.json
echo "SMOKE_RC=$?"; date
