#!/usr/bin/env bash
# usage: after_fit.sh <fit job name> <gpu> <M> <SRC> : when the fit job ends OK, queue its smoke + core evals on <gpu>
F=$1; G=$2; M=$3; SRC=$4
until grep -q "end $F rc=" /root/rs/q/worker$G.log; do sleep 30; done
grep -q "end $F rc=0" /root/rs/q/worker$G.log || { echo "$F failed"; exit 1; }
bash /root/rs/map_eval_jobs.sh $M $G smoke $SRC
bash /root/rs/map_eval_jobs.sh $M $G core $SRC
echo "queued $(date -u +%FT%TZ)"
