#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ubuntu/instruct-coder-run-20261020
WORKTREE=/home/ubuntu/jcode-instruct-coder-20261020
PY=/home/ubuntu/kv-venv/bin/python
SAMPLES="$ROOT/code-curriculum-v1/python-repos.jsonl"
CONFIG="$ROOT/qwen3-30b-instruct-to-coder.yaml"
MAPPER="$ROOT/ridge-v1/mapper-k1.safetensors"
WRAPPER="$ROOT/run_residual_with_local_samples.py"
CAMPAIGN="$ROOT/adapter-campaign-v1"
mkdir -p "$CAMPAIGN/pilots"
export HF_HOME=/home/ubuntu/hf
export HF_HUB_CACHE=/home/ubuntu/hf/hub
export HF_DATASETS_CACHE=/home/ubuntu/hf/datasets
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$WORKTREE/research:$WORKTREE"

run_arm() {
  local gpus="$1" name="$2" base="$3" kind="$4" rank="$5"
  local out="$CAMPAIGN/pilots/$name"
  mkdir -p "$out"
  echo "[$(date -u +%FT%TZ)] START $name GPUs=$gpus"
  CUDA_VISIBLE_DEVICES="$gpus" "$PY" -u "$WRAPPER" \
    --samples-jsonl "$SAMPLES" \
    --config "$CONFIG" \
    --mapper "$MAPPER" \
    --output-dir "$out" \
    --base-mode "$base" \
    --feature-mode base \
    --residual-kind "$kind" \
    --rank "$rank" \
    --sample-offset 0 \
    --train-samples 64 \
    --val-samples 16 \
    --final-samples 0 \
    --steps 20 \
    --rollout-steps 16 \
    --lr 0.0003 \
    --lr-schedule cosine \
    --min-lr 0.00003 \
    --warmup-steps 2 \
    --kv-warmup-steps 0 \
    --weight-decay 0 \
    --batch-size 1 \
    --residual-scale 1.0 \
    --objective native_8b_kl \
    --max-seq-len 256 \
    --eval-every 10 \
    --save-every 10 \
    --seed 20261021 \
    --source-device cuda:0 \
    --target-device cuda:1 \
    --dtype bfloat16 \
    --local-files-only \
    --no-resume 2>&1 | tee "$out/train.log"
  echo "[$(date -u +%FT%TZ)] DONE $name"
}

run_arm 0,1 direct-linear-r8 direct linear 8 &
pid1=$!
run_arm 2,3 direct-linear-r16 direct linear 16 &
pid2=$!
wait "$pid1"
wait "$pid2"

run_arm 0,1 direct-gated-r8 direct gated 8 &
pid3=$!
run_arm 2,3 ridge-linear-r8 ridge linear 8 &
pid4=$!
wait "$pid3"
wait "$pid4"

echo "[$(date -u +%FT%TZ)] ALL PILOTS DONE"
