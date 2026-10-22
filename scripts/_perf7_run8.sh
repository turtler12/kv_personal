idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7
date -u; idle
export CUDA_VISIBLE_DEVICES=0,1
timeout 400 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-32b --engine 64,192 --symm two_shot > $O/qe_def.log 2>&1; grep ENGINE $O/qe_def.log || tail -8 $O/qe_def.log
NCCL_GRAPH_MIXING_SUPPORT=0 timeout 400 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-32b --engine 64,192 > $O/qe_nomix.log 2>&1; grep ENGINE $O/qe_nomix.log | sed 's/^ENGINE /ENGINE-NOMIX /' || tail -8 $O/qe_nomix.log
timeout 400 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-8b --engine 64,192 --symm two_shot > $O/q8e_def.log 2>&1; grep ENGINE $O/q8e_def.log || tail -8 $O/q8e_def.log
NCCL_GRAPH_MIXING_SUPPORT=0 timeout 400 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-8b --engine 64,192 > $O/q8e_nomix.log 2>&1; grep ENGINE $O/q8e_nomix.log | sed 's/^ENGINE /ENGINE-NOMIX /' || tail -8 $O/q8e_nomix.log
date -u
