#!/bin/bash
# full 1013_p1-style GLM plot: 10 reasoning-on groups (GLM-5.3 has no thinking-off mode), first 200 items each
# usage: plot_full.sh OUT [CFG]
OUT=${1:-/root/kvt/plots/1018_glm5_accuracy_full.png}; CFG=${2:-rc-0d2800dd76de}
source /root/scorer_env.sh
export KVT_REASON_ROOT=/root/kvt/reason MPLBACKEND=Agg KVT_BCB_ROOT=/root/bcb KVT_BCB_PYTHON=/root/bcb/venv/bin/python
D=""; for b in hellaswag piqa arc_challenge quality_d50q10 contractnli_d50q10 bamboo_paperqa_16k longhealth_test longbench2_28k; do D="$D --drop-bench $b"; done
S="--bench-sub deveval=deveval_think --bench-sub qmsum=qmsum_think --bench-sub math500=math500_think --bench-sub bcb=bcb_think"
N=""; for b in deveval_think qmsum_think math500_think bcb_think; do N="$N --bench-n $b=200"; done
nice -n 10 /opt/kv-venv/bin/python tools/plot_1013_p1.py --receiver-pair glm4.7-flash-to-glm5.3 --receiver-cfg $CFG \
  --receiver-name "generic sup1k" --out $OUT --names GLM-4.7-Flash GLM-5.3 --tick-names Flash 5.3 \
  --deveval-scorer deveval-score-v2-clean --examples 200 $S $N $D \
  --header-line "Every arm thinking on, reasoning effort high (GLM-5.3 has no thinking-off mode); first 200 items of every eval (BAMBOO / LongBench v2: all)." \
  --header-line "Natives via OpenRouter fp8 (GLM-5.3: Z.AI / Sail; GLM-4.7-Flash: Venice); map arm hosted (HF, GLM-5.3 FP8 on 7xH200), ctx split; same sampling / seed / budgets as the natives." \
  --no-validate 2>&1 | grep -v "Warning\|dataset\|Found the latest" | tail -40
