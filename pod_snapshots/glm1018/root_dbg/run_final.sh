#!/bin/bash
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7
date; /opt/kv-venv5/bin/python tools/glm5_smoke.py map --source-device cuda:0 --doc-len 8192 --stage2-doc 10240 --stage2-cont 1024 --out /root/glm5_smoke_map3.json > /root/logs/smoke_map3.log 2>&1
echo "MAP3_RC=$?"; date
/opt/kv-venv5/bin/python tools/glm5_smoke.py parity --source-device cuda:0 --out /root/glm5_parity3.jsonl > /root/logs/parity3.log 2>&1
echo "PARITY3_RC=$?"; date
