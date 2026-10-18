#!/usr/bin/env bash
# remaining plot-eval natives: 14B everything, 32B think extensions (explicit batch = the existing result key) + gen
P=/opt/kv-venv/bin/python
R="$P -m kvt.reason --prefill 1.7B --arms B"
{
printf 'n14_offqa_long\t%s\n' "$P tools/native_eval.py --models 14B --benchmarks contractnli_d50q10 bamboo_paperqa_16k longhealth_test --option-format letters --examples 500"
printf 'n14_offqa_short\t%s\n' "$P tools/native_eval.py --models 14B --benchmarks hellaswag piqa arc_challenge --option-format text --examples 500"
for b in quality_d50q10_think contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think; do
  printf 'n14_%s\t%s\n' "$b" "$R --decode 14B --bench $b --examples 500 --batch auto --retry-oob-from 4096 --max-new 8192"
done
printf 'n14_math500\t%s\n' "$R --decode 14B --bench math500 --examples 500 --batch auto --retry-oob-from 4096 --max-new 16384"
printf 'n14_bcb\t%s\n' "$R --decode 14B --bench bcb --examples 500 --batch auto --retry-oob-from 4096 --max-new 16384"
printf 'n32_quality_think\t%s\n' "$R --decode 32B --bench quality_d50q10_think --examples 500 --batch 17 --retry-oob-from 4096 --max-new 8192"
printf 'n32_contractnli_think\t%s\n' "$R --decode 32B --bench contractnli_d50q10_think --examples 500 --batch 18 --retry-oob-from 4096 --max-new 8192"
printf 'n32_longhealth_think\t%s\n' "$R --decode 32B --bench longhealth_test_think --examples 200 --batch 11 --retry-oob-from 4096 --max-new 8192"
printf 'n32_math500\t%s\n' "$R --decode 32B --bench math500 --examples 500 --batch auto --retry-oob-from 4096 --max-new 16384"
printf 'n32_bcb\t%s\n' "$R --decode 32B --bench bcb --examples 500 --batch auto --retry-oob-from 4096 --max-new 16384"
} > /root/rs/q/rest_natives.txt
flock /root/rs/q/lock0 -c "cat /root/rs/q/rest_natives.txt >> /root/rs/q/gpu0.txt"
wc -l /root/rs/q/gpu0.txt
