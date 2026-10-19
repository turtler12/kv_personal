#!/bin/bash
until grep -q BENCH_EAGER_RC /root/logs/run_bench3.log; do sleep 15; done
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_DOMAIN_DIR=/root/hf/kvt-raw/domain KVT_SELFSTUDY_DIR=/root/kvt/selfstudy
export KVT_GLM5_POLICY=/root/kvt/policy/glm5.3_cap1024.json KVT_GLM5_EFFORT=high KVT_TOKCACHE_DIR=/root/kvt/tokcache
date; /opt/kv-venv5/bin/python tools/glm5_stage2_bench.py --docs 6 --experts default --capture-chunks 1024 2048 --batched 4 8 --out /root/bench_default.json > /root/logs/bench_default2.log 2>&1; echo "BENCH_DEFAULT2_RC=$?"; date
