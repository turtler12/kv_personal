#!/bin/bash
# GPU-3 chain (one process tree, no pgrep waits): oracle rows, alpha dose-response, teacher-forced copy tests.
cd /root/kvc_mrcr
S=scratchpads/mrcr/probe_queue.sh
bash $S 3 mrcr@off "mrcr-gold|slots=k,v;rows=gold" "mrcr-inst|slots=k,v;rows=instances"
bash $S 3 mrcr@off "mrcr-a25|slots=k,v;alpha=0.25" "mrcr-a50|slots=k,v;alpha=0.5" "mrcr-a75|slots=k,v;alpha=0.75" "mrcr-a50-asst|slots=k,v;rows=assistant;alpha=0.5"
source /root/kvc/scripts/env.sh
export PYTHONPATH=/root/kvc_mrcr CUDA_VISIBLE_DEVICES=3
for spec in "ct-map|sup1k_tok|" "ct-task|task_mrcr_tok|" "ct-asst|sup1k_tok|slots=k,v;rows=assistant" "ct-native|sup1k_tok|slots=k,v"; do
  IFS='|' read -r tag map mode <<< "$spec"
  [ -f /root/kvt/probe/$tag/copytest_summary.json ] && continue
  $UV_PROJECT_ENVIRONMENT/bin/python scratchpads/mrcr/copytest.py --tag $tag --map $map --mode "$mode" > /root/kvt/logs/mrcr/copytest_$tag.log 2>&1
  grep COPYTEST /root/kvt/logs/mrcr/copytest_$tag.log || { echo "FAILED $tag"; tail -3 /root/kvt/logs/mrcr/copytest_$tag.log; }
done
