#!/bin/bash
# ONE serial reader from /workspace -> local: HF_HOME (datasets + kvt-raw), selfstudy corpus, the sup1k run config.
set -u
R="rsync -rl --no-perms --no-owner --no-group --omit-dir-times"
mkdir -p /root/hf /root/kvt/{q,logs,plots,runs,runconfigs,cache,reason,mappers,selfstudy}
$R /workspace/lambda_OT/hf/datasets /workspace/lambda_OT/hf/kvt-raw /root/hf/ && echo "hf ok"
$R /workspace/lambda_OT/kvt/reasoning_corpus/ /root/kvt/selfstudy/ && echo "selfstudy ok"
$R /workspace/lambda_OT/kvt/v2_sup1k/runconfigs/rc-8660e1807241.json /root/kvt/runconfigs/ && echo "rc ok"
du -sh /root/hf /root/kvt/selfstudy; df -h / | tail -1
echo RESTORE_DONE
