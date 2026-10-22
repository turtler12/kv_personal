#!/bin/bash
# Q35-S1FIX nu sweep 1..6 (h-feature scheme, sup1k stage-1 settings) from the cached moments d24d376dee72f1ec in this
# KVT_HOT; GPU = $GPU. Keeps map:sup1k (maps/<pair>/39aa08c0bb4c5ba7) untouched: nu_sweep writes only stage-1 units
# and the sweep table. Never writes /workspace.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%FT%TZ) $*"; }
M=$KVT_HOT/maps/qwen3.5-0.8b__qwen3.5-4b/39aa08c0bb4c5ba7
sha_before=$(sha256sum "$M/record.json" | cut -c1-16); stat -c '%s %Y' "$M/map.safetensors"
say "start GPU $CUDA_VISIBLE_DEVICES map record sha $sha_before"
.venv/bin/python -m kvt fit --pair qwen3.5-0.8b__qwen3.5-4b --map sup1k --stage1-only --nu 1,2,3,4,5,6
say SWEEP_DONE
stat -c '%s %Y' "$M/map.safetensors"; echo "map record sha after $(sha256sum "$M/record.json" | cut -c1-16)"
T=$(ls -td $KVT_HOT/stats/qwen3.5-0.8b__qwen3.5-4b/d24d376dee72f1ec/nu-sweep-*/ | head -1)
cp "$T/table.json" "$KVT_HOT/s1fix_sweep_table.json"
.venv/bin/python scratchpads/qwen35/s1fix_knee.py "$T/table.json" "$KVT_HOT/s1fix_knee.png" 1.3012 1.5064
say KNEE_DONE
