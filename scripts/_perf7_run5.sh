idle() { for i in $(seq 60); do n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$n" = 0 ] && return 0; sleep 5; done; echo "GPUS BUSY:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; }
R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7
date -u; idle
timeout 420 $R --nproc-per-node 4 tests/tp/gpu_validate.py run --model mistral-128b --out $O/v_def > $O/v_def.log 2>&1; grep RESULT $O/v_def.log | cut -c1-600 || tail -5 $O/v_def.log
date -u; idle
NCCL_GRAPH_MIXING_SUPPORT=0 timeout 420 $R --nproc-per-node 4 tests/tp/gpu_validate.py run --model mistral-128b --out $O/v_nomix > $O/v_nomix.log 2>&1; grep RESULT $O/v_nomix.log | cut -c1-600 | sed 's/^RESULT /RESULT-NOMIX /' || tail -5 $O/v_nomix.log
date -u; idle
CUDA_VISIBLE_DEVICES=0,1 timeout 300 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-32b --no-graph --prof-steps 0 --steps 16 > $O/qe_def.log 2>&1; grep RESULT $O/qe_def.log | sed 's/^RESULT /RESULT-EAGER /' || tail -5 $O/qe_def.log
CUDA_VISIBLE_DEVICES=0,1 NCCL_GRAPH_MIXING_SUPPORT=0 timeout 300 $R --nproc-per-node 2 tests/tp/decode_profile.py --model qwen3-32b --no-graph --prof-steps 0 --steps 16 > $O/qe_nomix.log 2>&1; grep RESULT $O/qe_nomix.log | sed 's/^RESULT /RESULT-EAGER-NOMIX /' || tail -5 $O/qe_nomix.log
date -u; idle
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout 420 .venv/bin/python tests/tp/decode_profile.py --model mistral-128b --layer-split --prof-steps 2 --steps 16 > $O/m_split.log 2>&1; grep RESULT $O/m_split.log | cut -c1-900 | sed 's/^RESULT /RESULT-SPLIT /' || tail -5 $O/m_split.log
date -u; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
