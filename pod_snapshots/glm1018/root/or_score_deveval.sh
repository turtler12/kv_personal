#!/bin/bash
# DevEval v2-clean scoring (CPU) of the OpenRouter native files: bash or_score_deveval.sh <model>
source /root/scorer_env.sh
D=/root/kvt/reason/deveval_think/native/$1
nice -n 10 /opt/kv-venv/bin/python -m kvt.gen_deveval score $D/*.jsonl --workers 12 --retry-workers 6
echo "SCORED $1 rc=$?"
