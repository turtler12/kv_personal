#!/usr/bin/env bash
# Generate the kvt accuracy heatmaps ON RunPod, then auto-copy them to ./plots/ locally.
#
# Usage:
#   tools/kvt_plot.sh                                   # all benchmarks, models 0.6B 1.7B 4B
#   tools/kvt_plot.sh --benchmarks piqa --models 0.6B 1.7B 4B
#
# Pod connection is read from env (defaults to the current pod):
#   KVT_POD   (default root@81.27.69.179)
#   KVT_PORT  (default 50855)
#   KVT_LOCAL_PLOTS  local dir to copy into (default ./plots)
set -euo pipefail
POD="${KVT_POD:-root@81.27.69.179}"
PORT="${KVT_PORT:-50855}"
LOCAL_DIR="${KVT_LOCAL_PLOTS:-plots}"

ssh -o StrictHostKeyChecking=accept-new -p "$PORT" "$POD" \
  "cd /opt/kv_cache && source /workspace/kvenv.sh && uv run --project research/kv-transfer python -m kvt plot $*"

mkdir -p "$LOCAL_DIR"
scp -P "$PORT" "$POD:/workspace/kvt/plots/*.png" "$LOCAL_DIR/"
echo "copied heatmaps -> $LOCAL_DIR/"
