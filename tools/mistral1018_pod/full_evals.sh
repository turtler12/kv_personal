#!/bin/bash
# append the 13 full-eval jobs (no long-QA _think benches: dropped by the user; all 3 arms, B200, 2 GPUs) for the winning map: bash full_evals.sh <run-config json> <rc-hash>
RC=$1; H=$2; P=/opt/kv-venv/bin/python
G="KVT_RECEIVER_GPUS=0,1 KVT_MODEL_GPUS=mistral-128B=2 KVT_RECEIVER_GPU0_SHARE=1.0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
EB="$G $P -m kvt evaluate-benchmark --prefill ministral-3B --decode mistral-128B --gpus 1 --bos --examples 200 --run-config $RC"
R="$G $P -m kvt.reason --prefill ministral-3B --decode mistral-128B --arms A B --cfg $H --batch 8"
{
printf '%s\t%s\n' full_deveval "$R --bench deveval --examples 500 --retry-oob-from 1024 --max-new 4096"
printf '%s\t%s\n' full_qmsum "$R --bench qmsum --examples 274 --retry-oob-from 512 --max-new 1024"
printf '%s\t%s\n' full_longqa "$EB --transfer-split ctx --option-format letters --benchmarks quality_d50q10 contractnli_d50q10 bamboo_paperqa_16k longhealth_test longbench2_28k"
printf '%s\t%s\n' full_math500 "$R --bench math500 --examples 200 --retry-oob-from 4096 --max-new 16384"
printf '%s\t%s\n' full_bcb "$R --bench bcb --examples 200 --retry-oob-from 4096 --max-new 16384"
printf '%s\t%s\n' full_shortqa "$EB --option-format text --benchmarks hellaswag piqa arc_challenge"
printf '%s\t%s\n' full_zebralogic_cot "$R --bench zebralogic_cot --examples 200 --retry-oob-from 4096 --max-new 8192"
} >> /root/m18/q/big.txt
cut -c1-60 /root/m18/q/big.txt
