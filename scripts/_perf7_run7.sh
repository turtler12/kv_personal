idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7
export NCCL_GRAPH_MIXING_SUPPORT=0   # isolated replay loops only: matches the engine's step time (see report)
date -u; idle
timeout 500 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --patches noscale,vocab --prof-steps 4 --trace $O/m_p.json > $O/m_p.log 2>&1; grep RESULT $O/m_p.log | cut -c1-1200 || tail -8 $O/m_p.log
date -u; idle
timeout 500 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --rows 64 --prompt-len 4096 --steps 32 --prof-steps 4 --trace $O/m_long.json > $O/m_long.log 2>&1; grep RESULT $O/m_long.log | cut -c1-1500 | sed 's/^RESULT /RESULT-LONG /' || tail -8 $O/m_long.log
date -u; idle
CUDA_VISIBLE_DEVICES=0,1 timeout 300 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-32b --patches vocab --prof-steps 0 > $O/q_p.log 2>&1; grep RESULT $O/q_p.log | cut -c1-700 || tail -8 $O/q_p.log
date -u
