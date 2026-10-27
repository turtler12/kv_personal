#!/bin/bash
# Hy-1.8B -> Hy3 on one pod (4x B300 / 8x H200), one chain; log /root/hy3run/drive.log. Run from the hy3 checkout:
#   nohup bash scratchpads/hy3/drive.sh > /dev/null 2>&1 &
# 1. 1.8B weights; natives runner (Hy3 + q-only on OpenRouter, the 1.8B on local GPUs) while Hy3 downloads
# 2. Hy3 weights (598 GB); pause the natives runner (its KV pools would compete with Hy3 for GPU memory)
# 3. stage-1 nu sweep at TP (one moments pass; every nu's stage-1 base is stored, nu 10's reused by the fit)
# 4. `kvt up hy3-tok`: answers (refused rows recorded), stage 2 at nu 10, mapped evals, natives resumed, plots
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/env.sh
P="$UV_PROJECT_ENVIRONMENT/bin/python"
L=/root/hy3run; mkdir -p $L
say() { echo "$(date -u +%FT%TZ) $*" >> $L/drive.log; }
say "start at $(git rev-parse --short HEAD)"
$P -m kvt weights --model hy-1.8b > $L/w18.log 2>&1; say "1.8B weights rc=$?"
$P -m kvt up configs/pipelines/hy3-natives.toml > $L/natives_up.log 2>&1; say "natives runner up rc=$?"
$P -m kvt weights --model hy3 > $L/w3.log 2>&1; rc=$?; say "Hy3 weights rc=$rc"
[ $rc -eq 0 ] || { say "STOP: Hy3 weights failed"; exit 1; }
$P -m kvt stop configs/pipelines/hy3-natives.toml > $L/natives_stop.log 2>&1; say "natives runner pausing rc=$?"
while ps aux | grep -qE "[k]vt (run|step).*hy3-natives"; do sleep 10; done   # its steps hold GPU memory until they exit
say "natives runner and its steps exited"
$P -m kvt fit --pair hy-1.8b__hy3 --map sup1k_nu10_tok --nu 2,4,8,10,16,32 > $L/sweep.log 2>&1; rc=$?
say "nu sweep rc=$rc: $(grep -m1 'nu sweep written' $L/sweep.log)"
[ $rc -eq 0 ] || { say "STOP: nu sweep failed"; exit 1; }
$P -m kvt up configs/pipelines/hy3-tok.toml > $L/tok_up.log 2>&1; say "hy3-tok runner up rc=$?"
