#!/bin/bash
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache; git log --oneline -1
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_DOMAIN_DIR=/root/hf/kvt-raw/domain KVT_SELFSTUDY_DIR=/root/kvt/selfstudy
export KVT_GLM5_POLICY=/root/kvt/policy/glm5.3_cap1024.json KVT_GLM5_EFFORT=high KVT_TOKCACHE_DIR=/root/kvt/tokcache
date; /opt/kv-venv5/bin/python tools/glm5_stage2_bench.py --docs 8 --experts default --out /root/bench_default.json > /root/logs/bench_default.log 2>&1; echo "BENCH_DEFAULT_RC=$?"; date
/opt/kv-venv5/bin/python tools/glm5_stage2_bench.py --docs 3 --experts eager --capture-docs 1 --out /root/bench_eager.json > /root/logs/bench_eager.log 2>&1; echo "BENCH_EAGER_RC=$?"; date
