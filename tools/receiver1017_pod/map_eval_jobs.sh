#!/usr/bin/env bash
# usage: map_eval_jobs.sh <M> <gpu> <smoke|core|rest>  -- append the 1.7B->M generic-map (rc-8660e1807241) eval jobs
M=$1; G=$2; WHAT=$3; SRC=${4:-1.7B}; T=$( [ "$SRC" = 1.7B ] && echo m${M} || echo s${SRC}_${M} )
P=/opt/kv-venv/bin/python
RC=/root/rs/runconfigs/rc-8660e1807241.json
EB="$P -m kvt evaluate-benchmark --prefill $SRC --decode $M --run-config $RC --transfer-split ctx --gpus all"
R="$P -m kvt.reason --prefill $SRC --decode $M --cfg rc-8660e1807241 --batch auto"
out=/root/rs/q/tmp_jobs_${T}_$WHAT.txt; : > $out
add() { printf '%s\t%s\n' "$1" "$2" >> $out; }
case $WHAT in
smoke)
  add "${T}_smoke_zebra10" "$R --bench zebralogic --examples 10 --retry-oob-from 4096 --max-new 8192"
  add "${T}_smoke_quality50" "$EB --benchmarks quality_d50q10 --option-format letters --examples 50" ;;
core)
  add "${T}_offqa_core" "$EB --benchmarks quality_d50q10 longbench2_28k --option-format letters --examples 500"
  add "${T}_zebra" "$R --bench zebralogic --examples 200 --retry-oob-from 4096 --max-new 8192"
  add "${T}_deveval" "$R --bench deveval --examples 500 --retry-oob-from 1024 --max-new 4096"
  add "${T}_qmsum" "$R --bench qmsum --examples 274 --retry-oob-from 512 --max-new 1024" ;;
rest)
  add "${T}_offqa_long" "$EB --benchmarks contractnli_d50q10 bamboo_paperqa_16k longhealth_test --option-format letters --examples 500"
  add "${T}_offqa_short" "$P -m kvt evaluate-benchmark --prefill $SRC --decode $M --run-config $RC --gpus all --benchmarks hellaswag piqa arc_challenge --option-format text --examples 500"
  for b in quality_d50q10_think contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think; do
    add "${T}_$b" "$R --bench $b --examples 500 --retry-oob-from 4096 --max-new 8192"
  done
  add "${T}_math500" "$R --bench math500 --examples 500 --retry-oob-from 4096 --max-new 16384"
  add "${T}_bcb" "$R --bench bcb --examples 500 --retry-oob-from 4096 --max-new 16384" ;;
esac
flock /root/rs/q/lock$G -c "cat $out >> /root/rs/q/gpu$G.txt"
cat $out | cut -c1-140
