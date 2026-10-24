#!/bin/bash
# Run arms on a non-canonical slice, one after another on one GPU: slice_queue.sh <gpu> <eval> <slice> "<tag>|<node or map:name>" ...
gpu=$1; ev=$2; sl=$3; shift 3
source /root/kvc/scripts/env.sh
export PYTHONPATH=/root/kvc_mrcr CUDA_VISIBLE_DEVICES=$gpu
cd /root/kvc_mrcr
for spec in "$@"; do
  tag=${spec%%|*}; arm=${spec#*|}
  [ -f /root/kvt/probe/$tag/summary.json ] && { echo "skip $tag"; continue; }
  case $arm in
    map:*) extra=(--map "${arm#map:}") ;;
    *) extra=(--node "$arm") ;;
  esac
  $UV_PROJECT_ENVIRONMENT/bin/python scratchpads/mrcr/probe.py --tag $tag --eval $ev --slice $sl "${extra[@]}" > /root/kvt/logs/mrcr/probe_$tag.log 2>&1
  grep SUMMARY /root/kvt/logs/mrcr/probe_$tag.log || { echo "FAILED $tag"; tail -3 /root/kvt/logs/mrcr/probe_$tag.log; }
done
