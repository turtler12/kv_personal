#!/usr/bin/env bash
# enqueue Phase-1 jobs (run once on the pod)
Q=/root/rs/q; mkdir -p $Q
P=/opt/kv-venv/bin/python
R="$P -m kvt.reason --prefill 1.7B --arms B --batch auto"
{
printf 'n32_deveval\t%s\n' "$R --decode 32B --bench deveval --examples 500 --retry-oob-from 1024 --max-new 4096"
printf 'n32_qmsum\t%s\n' "$R --decode 32B --bench qmsum --examples 274 --retry-oob-from 512 --max-new 1024"
} >> $Q/gpu0.txt
{
printf 'n14_qa\t%s\n' "$P tools/native_eval.py --models 14B --benchmarks quality_d50q10 longbench2_28k --option-format letters --examples 500"
printf 'n14_deveval\t%s\n' "$R --decode 14B --bench deveval --examples 500 --retry-oob-from 1024 --max-new 4096"
printf 'n14_qmsum\t%s\n' "$R --decode 14B --bench qmsum --examples 274 --retry-oob-from 512 --max-new 1024"
printf 'n14_zebra\t%s\n' "$R --decode 14B --bench zebralogic --examples 200 --retry-oob-from 4096 --max-new 8192"
} >> $Q/gpu1.txt
