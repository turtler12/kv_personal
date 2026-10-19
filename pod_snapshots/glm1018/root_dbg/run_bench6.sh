#!/bin/bash
until grep -q BENCH_CAPTURE_RC /root/logs/run_bench5.log; do sleep 15; done
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7
date; /opt/kv-venv5/bin/python tools/glm5_decode_bench.py --rows 2 --parity-only --out /root/bench_decode_parity.json > /root/logs/bench_decode_parity.log 2>&1; echo "BENCH_PARITY_RC=$?"; date
