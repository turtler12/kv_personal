idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
date -u; idle
timeout 600 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --symm two_shot,multimem,one_shot --trace /root/kvt-test/tp-perf7/m128_tp4b.json 2>&1 | grep "RESULT\|Error\|error" | tail -5
date -u; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
NCCL_GRAPH_MIXING_SUPPORT=0 timeout 120 $R --nproc-per-node 4 tests/tp/ar_bench.py --rows 32 2>&1 | grep "AR \|Error" | sed 's/^AR /AR-NOMIX /'
idle; NCCL_GRAPH_MIXING_SUPPORT=0 timeout 400 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --prof-steps 0 2>&1 | grep "RESULT\|Error\|error" | sed 's/^RESULT /RESULT-NOMIX /' | tail -5
date -u; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
