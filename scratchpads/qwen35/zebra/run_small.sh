#!/bin/bash
O=$KVT_HOT/out; mkdir -p $O; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="scratchpads/qwen35/zebra/zebra_diag.py gen --bf16 --sizes 3x4 --k 8 --batch 8 --budget 8192"
for arm in ${ARMS:-kvt_on card_on cardbench_on kvt_off}; do
  .venv/bin/python $P --arm $arm --out $O/small3x4_${arm}_8k.jsonl > $O/small3x4_${arm}_8k.log 2>&1 &
done
[ -n "$CB" ] && .venv/bin/python scratchpads/qwen35/zebra/zebra_diag.py gen --bf16 --arm cardbench_on --k 20 --batch 20 --budget 4096 --out $O/cardbench_on.jsonl > $O/cardbench_on.log 2>&1 &
wait
grep -h SUMMARY $O/small*.log $O/cardbench_on.log
