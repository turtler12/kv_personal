#!/bin/bash
# pilot (< $3): 20 policy rows + the first 20 items of each bench for both models (rows are part of the full runs)
source /root/or_env.sh
mkdir -p /root/kvt/logs
L=/root/kvt/logs
$PY tools/or_native.py policy --raw-dir /root/kvt/or_policy/glm5.3 --limit 20 --workers 10 > $L/or_policy_pilot.log 2>&1 &
for m in glm5.3 glm4.7-flash; do
  for b in zebralogic quality_d50q10_think deveval_think; do
    $PY tools/or_native.py native --model $m --bench $b --examples 20 --workers 10 > $L/or_${m}_${b}_pilot.log 2>&1 &
  done
done
wait
echo PILOT_DONE
