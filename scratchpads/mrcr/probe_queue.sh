#!/bin/bash
# Run probe arms one after another on one GPU: probe_queue.sh <gpu> <eval> "<tag>|<mode>" ...
gpu=$1; ev=$2; shift 2
source /root/kvc/scripts/env.sh
export PYTHONPATH=/root/kvc_mrcr CUDA_VISIBLE_DEVICES=$gpu
cd /root/kvc_mrcr
for spec in "$@"; do
  tag=${spec%%|*}; mode=${spec#*|}
  [ -f /root/kvt/probe/$tag/summary.json ] && { echo "skip $tag"; continue; }
  $UV_PROJECT_ENVIRONMENT/bin/python scratchpads/mrcr/probe.py --tag $tag --eval $ev --mode "$mode" $EXTRA > /root/kvt/logs/mrcr/probe_$tag.log 2>&1
  grep SUMMARY /root/kvt/logs/mrcr/probe_$tag.log || { echo "FAILED $tag"; tail -3 /root/kvt/logs/mrcr/probe_$tag.log; }
done
