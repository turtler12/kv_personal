#!/bin/bash
until grep -q BENCH_DEFAULT2_RC /root/logs/run_bench4.log; do sleep 15; done
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_DOMAIN_DIR=/root/hf/kvt-raw/domain KVT_TOKCACHE_DIR=/root/kvt/tokcache
date; /opt/kv-venv5/bin/python tools/glm5_capture_bench.py --chunks 1024 2048 4096 --batch2-chunk 2048 --profile-chunk 2048 --out /root/bench_capture.json > /root/logs/bench_capture.log 2>&1; echo "BENCH_CAPTURE_RC=$?"; date
