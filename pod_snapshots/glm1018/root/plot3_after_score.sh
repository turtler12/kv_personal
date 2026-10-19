#!/bin/bash
# user 2026-10-19 16:2x: after DevEval scoring, ONLY the 3-eval plot (ZebraLogic, QuALITY-think, DevEval-think); the
# 7-eval extension (overnight.sh) is paused. Then the pod is idle.
L=/root/logs; P=/root/kvt/plots; W=/workspace/lambda_OT/kvt/glm1018/plots
until grep -q "SCORE_DONE" $L/score_after_evals.log 2>/dev/null; do sleep 60; done
source /root/scorer_env.sh
export KVT_REASON_ROOT=/root/kvt/reason MPLBACKEND=Agg
D=""; for b in hellaswag piqa arc_challenge quality_d50q10 contractnli_d50q10 bamboo_paperqa_16k longhealth_test longbench2_28k \
  contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think qmsum math500 bcb; do D="$D --drop-bench $b"; done
nice -n 10 /opt/kv-venv/bin/python tools/plot_1013_p1.py --receiver-pair glm4.7-flash-to-glm5.3 --receiver-cfg rc-0d2800dd76de \
  --receiver-name "generic sup1k" --out $P/1018_glm5_accuracy.png --names GLM-4.7-Flash GLM-5.3 --tick-names Flash 5.3 \
  --deveval-scorer deveval-score-v2-clean --examples 200 --bench-sub deveval=deveval_think --bench-n deveval_think=200 $D \
  --header-line "Every arm thinking on, reasoning effort high (GLM-5.3 has no thinking-off mode); first 200 items of each eval." \
  --header-line "Natives via OpenRouter fp8 (GLM-5.3: Z.AI / Sail; GLM-4.7-Flash: Venice); map arm hosted (HF, GLM-5.3 FP8 on 7xH200), ctx split; same sampling / seed / budgets as the natives." \
  --no-validate > $L/plot3.txt 2>&1
mkdir -p $W; cp $P/1018_glm5_accuracy.png $L/plot3.txt $W/
echo "PLOT3_DONE $(date -u)"
