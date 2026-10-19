#!/bin/bash
source /root/kvenv-glm.sh
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 CUDA_LAUNCH_BLOCKING=1 BISECT_T=8192
date; /opt/kv-venv5/bin/python /root/dbg/bisect2.py > /root/logs/bisect2.log 2>&1; echo "B2_RC=$?"; date
