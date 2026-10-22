#!/bin/bash
# perf scout round 8: stage-2 s/step profile, Qwen3-32B TP2 (trace) then Mistral-128B TP4 (trace).
set -u
O=$KVT_HOT/perf8; mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
date -u
timeout 600 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/tp/perf_stage2.py \
  --pair qwen3-1.7b__qwen3-32b --map sup1k --n 16 --steps 10 --prof-skip 6 --prof-steps 2 --whole-tgt-cache \
  --trace $O/q32tp2 2>&1 | grep -E "^PROFILE|^RESULT|Error|error|stage2 speed|recompute" | cut -c1-6000
date -u
