#!/bin/bash
# fixer round 8: stage-2 s/step BEFORE (KVT_TP_SPLIT_SOURCE=0) / AFTER (split source prefills), Mistral-128B TP4.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for mode in ${MODES:-0 1}; do
  date -u
  KVT_TP_SPLIT_SOURCE=$mode timeout 900 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 4 \
    tests/tp/perf_stage2.py --pair ${PAIR:-ministral-3b__mistral-128b} --map ${MAP:-sup1k_nu16} --n 16 --steps 10 \
    --prof-skip 6 --prof-steps 2 --whole-tgt-cache 2>&1 | grep -E "^PROFILE|^RESULT|Error|error|speed \{" \
    | sed "s/^/split=$mode /" | cut -c1-1500
done
date -u
