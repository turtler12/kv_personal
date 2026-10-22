idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7
date -u; idle
timeout 500 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --engine 64,192 --symm multimem > $O/e_def.log 2>&1; grep ENGINE $O/e_def.log || tail -8 $O/e_def.log
date -u; idle
NCCL_GRAPH_MIXING_SUPPORT=0 timeout 500 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --engine 64,192 > $O/e_nomix.log 2>&1; grep ENGINE $O/e_nomix.log | sed 's/^ENGINE /ENGINE-NOMIX /' || tail -8 $O/e_nomix.log
date -u
