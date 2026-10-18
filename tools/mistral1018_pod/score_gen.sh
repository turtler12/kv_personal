#!/bin/bash
# CPU scorers on the 1018 pod (never GPUs): bash /root/rs/score_gen.sh <deveval|bcb|math500|qmsum> <result.jsonl ...>
# Scores land beside each result file (deveval: <r>.scores.jsonl; bcb/math500/qmsum: _scores/<r>.scores.jsonl).
set -euo pipefail
source /root/rs/scorer_env.sh
b=$1; shift
W=${SCORE_WORKERS:-32}
case $b in
  deveval|deveval_think) nice -n 10 /opt/kv-venv/bin/python -m kvt.gen_deveval score "$@" --workers ${DEVEVAL_WORKERS:-12} --retry-workers ${DEVEVAL_RETRY_WORKERS:-6} ;;
  bcb|bcb_think) mkdir -p /nonexistent_path   # old pods' state (BigCodeBench/536 test_case_7 expects OSError writing there)
       nice -n 10 /opt/kv-venv/bin/python -m kvt.gen_bcb score "$@" --workers $W ;;
  math500) nice -n 10 /opt/kv-venv/bin/python -m kvt.gen_math500 score "$@" --workers $W ;;
  qmsum) for f in "$@"; do nice -n 10 /opt/kv-venv/bin/python tools/qmsum_score.py judge --file "$f" --workers ${JUDGE_WORKERS:-8}; done ;;
  *) echo "unknown bench $b"; exit 2 ;;
esac
