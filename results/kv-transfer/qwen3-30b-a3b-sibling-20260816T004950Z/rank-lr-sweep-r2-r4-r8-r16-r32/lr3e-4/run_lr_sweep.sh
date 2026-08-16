#!/usr/bin/env bash
set -euo pipefail
REPO=/home/ubuntu/kv_cache
ROOT=/home/ubuntu/kv-runs/qwen3-30b-lr-sweep-20260816T082130Z
WAIT_ROOT=/home/ubuntu/kv-runs/qwen3-30b-rank-sweep-middle-20260816T081740Z
BASE=/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z
CONFIG="$REPO/configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml"
MAPPER="$BASE/ridge/fit/mapper-k1.safetensors"
PY="$REPO/research/kv-transfer/.venv/bin/python"
export PYTHONPATH="$REPO/research:${PYTHONPATH:-}"
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
cd "$REPO/research/kv-transfer"
echo "[$(date -u +%FT%TZ)] QUEUED waiting_for=$WAIT_ROOT/COMPLETE" > "$ROOT/campaign.log"
until [ -f "$WAIT_ROOT/COMPLETE" ]; do
  if [ -f "$WAIT_ROOT/pid" ] && ! kill -0 "$(cat "$WAIT_ROOT/pid")" 2>/dev/null; then
    echo "[$(date -u +%FT%TZ)] BLOCKED middle-rank campaign exited without COMPLETE" | tee -a "$ROOT/campaign.log"
    exit 1
  fi
  sleep 60
done
{
  printf 'started_at_utc=%s\n' "$(date -u +%FT%TZ)"
  printf 'repo_commit=%s\n' "$(git -C "$REPO" rev-parse HEAD)"
  printf 'config_sha256=%s\n' "$(sha256sum "$CONFIG" | awk '{print $1}')"
  printf 'mapper_sha256=%s\n' "$(sha256sum "$MAPPER" | awk '{print $1}')"
  printf 'ranks=2,4,8,16,32\nbase_mode=direct\nlr=0.0003\nseed=20260816\n'
} > "$ROOT/metadata.txt"
for rank in 2 4 8 16 32; do
  out="$ROOT/direct-residual-r${rank}-lr3e-4"
  echo "[$(date -u +%FT%TZ)] START direct rank=$rank lr=0.0003" | tee -a "$ROOT/campaign.log"
  "$PY" -m router.research.real_kv_transfer.residual_rollout \
    --config "$CONFIG" --mapper "$MAPPER" --output-dir "$out" \
    --base-mode direct --residual-kind linear --rank "$rank" \
    --train-samples 32 --val-samples 4 --final-samples 0 \
    --steps 40 --rollout-steps 32 --lr 0.0003 --weight-decay 0 \
    --batch-size 1 --max-seq-len 256 --eval-every 5 --save-every 5 \
    --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
    --dtype bfloat16 --local-files-only \
    >> "$out.log" 2>&1
  echo "[$(date -u +%FT%TZ)] DONE direct rank=$rank lr=0.0003" | tee -a "$ROOT/campaign.log"
done
printf 'completed_at_utc=%s\n' "$(date -u +%FT%TZ)" >> "$ROOT/metadata.txt"
touch "$ROOT/COMPLETE"
echo "[$(date -u +%FT%TZ)] CAMPAIGN COMPLETE" | tee -a "$ROOT/campaign.log"
