#!/bin/bash
# all arms in parallel on the one visible GPU (0.8B, ~2 GB each); outputs on pod hot (not synced dirs)
O=$KVT_HOT/out; mkdir -p $O
P="scratchpads/qwen35/zebra/zebra_diag.py gen --bf16"
for arm in kvt_on card_on cardbench_on greedy_on kvt_off card_off; do
  .venv/bin/python $P --arm $arm --k 20 --batch 20 --budget 4096 --out $O/$arm.jsonl > $O/$arm.log 2>&1 &
done
.venv/bin/python $P --arm card_on --k 20 --batch 20 --budget 8192 --seed 1 --out $O/card_on_8k.jsonl > $O/card_on_8k.log 2>&1 &
.venv/bin/python $P --arm kvt_on --k 20 --batch 20 --budget 8192 --seed 1 --out $O/kvt_on_8k.jsonl > $O/kvt_on_8k.log 2>&1 &
.venv/bin/python $P --arm kvt_on --easy --k 10 --batch 10 --budget 4096 --out $O/easy_kvt_on.jsonl > $O/easy_kvt_on.log 2>&1 &
.venv/bin/python $P --arm card_on --easy --k 10 --batch 10 --budget 4096 --out $O/easy_card_on.jsonl > $O/easy_card_on.log 2>&1 &
wait
grep -h SUMMARY $O/*.log
