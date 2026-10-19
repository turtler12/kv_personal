#!/bin/bash
# after EVALS_DONE: DevEval-think mapped-arm scoring (v2-clean scorer, CPU)
until grep -q "EVALS_DONE\|fit gave up" /root/logs/evals_after_fit.log 2>/dev/null; do sleep 60; done
grep -q EVALS_DONE /root/logs/evals_after_fit.log || exit 1
source /root/scorer_env.sh
F=$(find /root/kvt/reason/deveval_think -path "*glm4.7-flash-to-glm5.3*" -name "*.jsonl" ! -name "*.scores.jsonl")
echo "files: $F"
nice -n 10 /opt/kv-venv/bin/python -m kvt.gen_deveval score $F --workers 12 --retry-workers 6 >> /root/logs/eval_deveval_score.log 2>&1
echo "SCORE_DONE rc=$? $(date -u)"
