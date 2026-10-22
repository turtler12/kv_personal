#!/bin/bash
O=$KVT_HOT/out; mkdir -p $O
P="scratchpads/qwen35/zebra/zebra_diag.py gen --bf16 --easy --k 10 --batch 10 --budget 4096"
T1='Tom has 3 apples. He buys 4 more apples and then eats 2. How many apples does he have now? Answer with the number, in the form "Answer: N".'
T2='There are 2 houses, numbered 1 and 2 from left to right. Alice and Bob each live in one house. Alice does not live in house 1. Who lives in house 1? Answer with the name, in the form "Answer: NAME".'
for arm in kvt_on card_on; do
  .venv/bin/python $P --arm $arm --easy-text "$T1" --easy-gold 5 --out $O/easy1_$arm.jsonl > $O/easy1_$arm.log 2>&1 &
done
wait
grep -h SUMMARY $O/easy1_*.log
