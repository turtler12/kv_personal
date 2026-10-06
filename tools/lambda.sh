#!/usr/bin/env bash
# Run a command on the Lambda node (kvt env, ~/kv_cache) and ALWAYS sync its plots back to ./plots/.
#
# Usage:
#   tools/lambda.sh                                       # just pull /lambda/nfs/OT/kvt/plots -> ./plots
#   tools/lambda.sh python -m kvt plot --out-dir /lambda/nfs/OT/kvt/plots --benchmarks piqa
#   tools/lambda.sh python tools/needle_plot.py --out /lambda/nfs/OT/kvt/plots/needle_1.7B-to-4B.png
#
# Commands run as `uv run --project research/kv-transfer <cmd>`. Anything written under
# /lambda/nfs/OT/kvt/plots/ on the node appears in ./plots/ here (gitignored), even if the command fails.
#   KVT_NODE         ssh target (default ubuntu@192.222.55.85)
#   KVT_LOCAL_PLOTS  local dir (default ./plots)
set -uo pipefail
NODE="${KVT_NODE:-ubuntu@192.222.55.85}"
LOCAL_DIR="${KVT_LOCAL_PLOTS:-plots}"
REMOTE_DIR=/lambda/nfs/OT/kvt/plots
rc=0
if [ $# -gt 0 ]; then
  ssh -A -o StrictHostKeyChecking=accept-new "$NODE" \
    "source /lambda/nfs/OT/kvenv.sh && cd ~/kv_cache && uv run -q --project research/kv-transfer $(printf '%q ' "$@")"
  rc=$?
fi
mkdir -p "$LOCAL_DIR"
rsync -a "$NODE:$REMOTE_DIR/" "$LOCAL_DIR/" && echo "synced $NODE:$REMOTE_DIR -> $LOCAL_DIR/"
exit $rc
