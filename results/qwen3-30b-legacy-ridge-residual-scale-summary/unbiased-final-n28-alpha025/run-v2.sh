#!/usr/bin/env bash
set -euo pipefail
REPO=/home/ubuntu/kv_cache
ROOT=/home/ubuntu/kv-runs/qwen3-30b-legacy-r8-alpha025-final-n28-20260816T222900Z
FOLLOWUP=/home/ubuntu/kv-runs/qwen3-30b-ridge-nn-improved-20260816T190100Z/conservative-scale-followup
BASE=/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z
CONFIG="$REPO/configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml"
MAPPER="$BASE/ridge/fit/mapper-k1.safetensors"
CHECKPOINT="$BASE/ridge-residual-r8/checkpoint-step-00070.pt"
PY="$REPO/research/kv-transfer/.venv/bin/python"
OUT="$ROOT/final-n28-alpha025"
export PYTHONPATH="$REPO/research:${PYTHONPATH:-}"
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$ROOT/campaign.log"; }
log "V2_QUEUED waiting_for=$FOLLOWUP/COMPLETE"
until [ -f "$FOLLOWUP/COMPLETE" ]; do
  if [ -f "$FOLLOWUP/pid" ] && ! kill -0 "$(cat "$FOLLOWUP/pid")" 2>/dev/null; then
    log "V2_BLOCKED followup exited without COMPLETE"
    exit 1
  fi
  # Parent process is the authoritative liveness check because this follow-up predates pid file creation.
  if ! pgrep -f "bash .*run_conservative_followup.sh" >/dev/null; then
    log "V2_BLOCKED followup process exited without COMPLETE"
    exit 1
  fi
  sleep 30
done
mkdir -p "$OUT"
cp "$CHECKPOINT" "$OUT/checkpoint.pt"
{
  printf 'checkpoint=%s\n' "$CHECKPOINT"
  printf 'checkpoint_sha256=%s\n' "$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
  printf 'mapper_sha256=%s\n' "$(sha256sum "$MAPPER" | awk '{print $1}')"
  printf 'protocol=fixed_rank8_step70_alpha0.25_train32_val4_final28_offset0_seed20260816\n'
  printf 'resume=default_true_via_cli_no_resume_boolean\n'
  printf 'purpose=untouched_n28_confirmation_of_posthoc_scale\n'
} > "$ROOT/metadata.txt"
log "V2_START final n=28 rank=8 step=70 alpha=0.25 default_resume=true"
cd "$REPO/research/kv-transfer"
"$PY" -m router.research.real_kv_transfer.residual_rollout \
  --config "$CONFIG" --mapper "$MAPPER" --output-dir "$OUT" \
  --base-mode ridge --residual-kind linear --rank 8 \
  --train-samples 32 --val-samples 4 --final-samples 28 --final-chunk-offset 0 \
  --steps 70 --rollout-steps 32 --lr 1e-4 --weight-decay 0 \
  --batch-size 1 --residual-scale 0.25 --max-seq-len 256 \
  --eval-every 5 --save-every 5 --seed 20260816 \
  --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 \
  --local-files-only \
  > "$ROOT/console-v2.log" 2>&1
printf 'completed_at_utc=%s\n' "$(date -u +%FT%TZ)" >> "$ROOT/metadata.txt"
touch "$ROOT/COMPLETE"
log "V2_COMPLETE final n=28 rank=8 step=70 alpha=0.25"
