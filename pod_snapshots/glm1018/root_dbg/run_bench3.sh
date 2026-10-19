#!/bin/bash
source /root/kvenv-glm.sh
unset HF_HUB_OFFLINE
cd /opt/kv_cache
export KVT_RECEIVER_GPUS=1,2,3,4,5,6,7 KVT_DOMAIN_DIR=/root/hf/kvt-raw/domain KVT_SELFSTUDY_DIR=/root/kvt/selfstudy
export KVT_GLM5_POLICY=/root/kvt/policy/glm5.3_cap1024.json KVT_GLM5_EFFORT=high KVT_TOKCACHE_DIR=/root/kvt/tokcache
date; /opt/kv-venv5/bin/python tools/glm5_stage2_bench.py --docs 6 --experts default --capture-chunks 1024 2048 --out /root/bench_default.json > /root/logs/bench_default.log 2>&1; echo "BENCH_DEFAULT_RC=$?"; date
/opt/kv-venv5/bin/python tools/glm5_decode_bench.py --rows 2 --new 128 --batch 16 32 --ctx 6000 --steps 32 --out /root/bench_decode.json > /root/logs/bench_decode.log 2>&1; echo "BENCH_DECODE_RC=$?"; date
/opt/kv-venv5/bin/python tools/glm5_stage2_bench.py --docs 2 --experts eager --capture-docs 1 --out /root/bench_eager.json > /root/logs/bench_eager.log 2>&1; echo "BENCH_EAGER_RC=$?"; date
