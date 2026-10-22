#!/bin/bash
# fixer round 9 GPU smoke (pod, under /root/gpu.lock; private KVT_HOT holding the freshly built generic-mix-v1-qwen3.5):
# the Qwen3.5 TP GPU tests (shard_hybrid_model rename) and stage-1 capture of the Qwen3.5 pair at TP2 on the new pin,
# split source on (default) vs off (KVT_TP_SPLIT_SOURCE=0, now read through kvt.paths): moments_sha must match.
set -uo pipefail
say() { echo "$(date -u +%FT%TZ) $*"; }
export OMP_NUM_THREADS=8
say start
KVT_TP_GPU=1 CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 600 .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/tp/test_qwen35.py -k gpu 2>&1 | tail -4
say TESTS_DONE
for mode in 1 0; do
  KVT_TP_SPLIT_SOURCE=$mode CUDA_VISIBLE_DEVICES=0,1 timeout 600 .venv/bin/python -m torch.distributed.run --standalone \
    --nproc-per-node 2 tests/tp/perf_stage1.py --pair qwen3.5-0.8b__qwen3.5-4b --map sup1k --docs 3 --no-timers \
    2>&1 | grep -vE "^\s*$|Warning|warn" | tail -6
  say "SPLIT=$mode DONE"
done
