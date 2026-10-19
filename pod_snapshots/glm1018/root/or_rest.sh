#!/bin/bash
# GLM eval set completion (1018): OpenRouter natives of BOTH models on the remaining benches, FIRST 200 items each.
# GLM-5.3: Sail Research fp8 (not under the new-account limit); GLM-4.7-Flash: Venice fp8 (its only up endpoint).
# Budgets: --retry-oob-from = the bench's registered max_new (4096); retry --max-new 8192 (math500_think: 16384, the
# MATH-500 protocol). qmsum_think / math500_think = the qmsum / math500 items WITH thinking (GLM-5.3 has no off mode).
source /root/or_env.sh
T=/root/or_code/tools/or_native.py
L=/root/kvt/logs
for b in contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think qmsum_think math500_think bcb_think; do
  mx=8192; [ $b = math500_think ] && mx=16384
  nice -n 10 $PY $T native --model glm5.3 --bench $b --examples 200 --max-new $mx --workers 12 --provider sail-research/fp8 > $L/or_rest_glm53_$b.log 2>&1 &
  nice -n 10 $PY $T native --model glm4.7-flash --bench $b --examples 200 --max-new $mx --workers 8 > $L/or_rest_flash_$b.log 2>&1 &
done
wait
# second passes: rows that got no reply
for b in contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think qmsum_think math500_think bcb_think; do
  mx=8192; [ $b = math500_think ] && mx=16384
  nice -n 10 $PY $T native --model glm5.3 --bench $b --examples 200 --max-new $mx --workers 4 --provider sail-research/fp8 >> $L/or_rest_glm53_$b.log 2>&1
  nice -n 10 $PY $T native --model glm4.7-flash --bench $b --examples 200 --max-new $mx --workers 4 >> $L/or_rest_flash_$b.log 2>&1
done
echo REST_DONE
