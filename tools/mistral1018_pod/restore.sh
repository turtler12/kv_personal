#!/bin/bash
# ONE serial reader from /workspace -> local: HF_HOME (datasets, kvt-raw), the 1018 store (nonqwen1018: nu8 map, DevEval /
# QMSum / QuALITY rows), the 128B policy answers, the bcb_env reference files, then the 1018-Mistral live mirror
# (mistral1018: everything sync_loop.sh wrote, incl. _resume / _base_cache) LAST so the newest state wins.
set -u
R="rsync -rl --no-perms --no-owner --no-group --omit-dir-times"
L=/workspace/lambda_OT; W=$L/kvt/nonqwen1018; M=$L/kvt/mistral1018
mkdir -p /root/hf /root/m18/{q,logs,plots,runs,policy_cont,deveval_logs} /root/rs/bcb_env
$R $L/hf/datasets $L/hf/kvt-raw /root/hf/ && echo "hf ok"
for d in runconfigs cache reason; do $R $W/$d/ /root/m18/$d/ && echo "nonqwen1018/$d ok"; done
mkdir -p /root/m18/mappers/ministral-3B-to-mistral-128B
$R $W/mappers/ministral-3B-to-mistral-128B/ /root/m18/mappers/ministral-3B-to-mistral-128B/ && echo "nu8 mappers ok"
$R $L/kvt/policy_answers/mistral-128B/cap1024/ /root/m18/policy_cont/ && echo "policy answers ok"
$R $L/kvt/bcb_env/ /root/rs/bcb_env/ && echo "bcb_env ok"
if [ -d $M ]; then $R $M/ /root/m18/ && echo "mistral1018 mirror ok"; fi
du -sh /root/hf /root/m18/* 2>/dev/null; df -h / | tail -1
echo RESTORE_DONE
