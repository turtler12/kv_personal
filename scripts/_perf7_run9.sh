idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7
date -u; idle
timeout 500 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --engine 64,192 --patches noscale,vocab > $O/e_p.log 2>&1; grep ENGINE $O/e_p.log || tail -8 $O/e_p.log
date -u; idle
timeout 400 $R --nproc-per-node 4 tests/tp/decode_profile.py --model mistral-128b --prof-steps 0 --blocks 1 > $O/m_fc.log 2>&1; grep RESULT $O/m_fc.log | cut -c1-400 || tail -8 $O/m_fc.log
date -u
