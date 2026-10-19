#!/bin/bash
source /root/kvenv-glm.sh
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 BISECT_T=8192
date; echo "A: no blocking, expandable_segments ON ($PYTORCH_ALLOC_CONF)"
/opt/kv-venv5/bin/python /root/dbg/bisect2.py > /root/logs/bisect3a.log 2>&1; echo "B3A_RC=$?"; date
echo "B: no blocking, expandable_segments OFF"
PYTORCH_ALLOC_CONF= /opt/kv-venv5/bin/python /root/dbg/bisect2.py > /root/logs/bisect3b.log 2>&1; echo "B3B_RC=$?"; date
