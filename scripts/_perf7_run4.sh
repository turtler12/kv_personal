idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7
P="tests/tp/decode_profile.py"
date -u; idle
timeout 400 $R --nproc-per-node 4 $P --model mistral-128b --symm two_shot,multimem --prof-steps 4 --trace $O/m_def.json > $O/m_def.log 2>&1; grep RESULT $O/m_def.log || tail -5 $O/m_def.log
date -u; idle
NCCL_GRAPH_MIXING_SUPPORT=0 timeout 400 $R --nproc-per-node 4 $P --model mistral-128b --symm multimem --prof-steps 4 --trace $O/m_nomix.json > $O/m_nomix.log 2>&1; grep RESULT $O/m_nomix.log | sed 's/^RESULT /RESULT-NOMIX /' || tail -5 $O/m_nomix.log
date -u; idle
CUDA_VISIBLE_DEVICES=0,1 timeout 300 $R --nproc-per-node 2 $P --model qwen3-32b --symm two_shot,multimem --prof-steps 4 --trace $O/q_def.json > $O/q_def.log 2>&1; grep RESULT $O/q_def.log || tail -5 $O/q_def.log
CUDA_VISIBLE_DEVICES=0,1 NCCL_GRAPH_MIXING_SUPPORT=0 timeout 300 $R --nproc-per-node 2 $P --model qwen3-32b --symm two_shot --prof-steps 4 --trace $O/q_nomix.json > $O/q_nomix.log 2>&1; grep RESULT $O/q_nomix.log | sed 's/^RESULT /RESULT-NOMIX /' || tail -5 $O/q_nomix.log
date -u; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
