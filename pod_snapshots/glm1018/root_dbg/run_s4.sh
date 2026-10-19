#!/bin/bash
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7
date; echo "S4a: smoke map 8192, expandable ON, no blocking"
/opt/kv-venv5/bin/python tools/glm5_smoke.py map --source-device cuda:0 --doc-len 8192 --out /root/glm5_smoke_s4a.json > /root/logs/smoke_s4a.log 2>&1; echo "S4A_RC=$?"; date
echo "S4b: smoke map 8192, expandable OFF, no blocking"
PYTORCH_ALLOC_CONF= /opt/kv-venv5/bin/python tools/glm5_smoke.py map --source-device cuda:0 --doc-len 8192 --out /root/glm5_smoke_s4b.json > /root/logs/smoke_s4b.log 2>&1; echo "S4B_RC=$?"; date
