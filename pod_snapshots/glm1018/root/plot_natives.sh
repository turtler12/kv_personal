#!/bin/bash
# GLM natives plot (no map yet): plot_1013_p1 --receiver-pair, 3 benches (ZebraLogic, QuALITY-think, DevEval-think)
source /root/scorer_env.sh
export KVT_REASON_ROOT=/root/kvt/reason MPLBACKEND=Agg
D=""; for b in hellaswag piqa arc_challenge quality_d50q10 contractnli_d50q10 bamboo_paperqa_16k longhealth_test longbench2_28k \
  contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think qmsum math500 bcb; do D="$D --drop-bench $b"; done
nice -n 10 /opt/kv-venv/bin/python tools/plot_1013_p1.py --receiver-pair glm4.7-flash-to-glm5.3 --receiver-cfg rc-0d2800dd76de \
  --receiver-name "generic sup1k (pending)" --out /root/kvt/plots/1018_glm5_accuracy.png --names GLM-4.7-Flash GLM-5.3 \
  --tick-names Flash 5.3 --deveval-scorer deveval-score-v2-clean --bench-sub deveval=deveval_think $D \
  --header-line "Natives via OpenRouter (GLM-5.3: Z.AI fp8 for ZebraLogic, Sail fp8 for QuALITY/DevEval; GLM-4.7-Flash: Venice fp8), reasoning effort high, thinking on; map pending." \
  --no-validate 2>&1 | grep -v Warning | tail -25
