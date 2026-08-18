#!/usr/bin/env bash
set -Eeuo pipefail

REPO=${REPO:-/home/ubuntu/kv_cache_30b_pure_mse_20260817T235700Z}
ROOT=${ROOT:-/home/ubuntu/kv-runs/qwen3-30b-ridge-pure-kv-mse-20260817T235700Z}
CONFIG="$REPO/configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml"
MAPPER=/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z/ridge/fit/mapper-k1.safetensors
PY=/home/ubuntu/kv_cache/research/kv-transfer/.venv/bin/python

mkdir -p "$ROOT"
export PYTHONPATH="$REPO/research:${PYTHONPATH:-}"
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TOKENIZERS_PARALLELISM=false

EXPECTED_CODE_SHA=ed2a7a33b6c65e374c85bb33528b7eb106d45bfa3621e7c605c8b9966544e247
EXPECTED_CONFIG_SHA=7299aea5c759c38f7d76f883ec898a29a4d0a92a5c03649a6dbca3618248ab49
EXPECTED_MAPPER_SHA=4dc482e7d0be2d1287407436b521798983567b2ce2230aa24c5cf5a4367eb51b
CODE="$REPO/research/router/research/real_kv_transfer/residual_rollout.py"
[[ "$(sha256sum "$CODE" | cut -d' ' -f1)" == "$EXPECTED_CODE_SHA" ]]
[[ "$(sha256sum "$CONFIG" | cut -d' ' -f1)" == "$EXPECTED_CONFIG_SHA" ]]
[[ "$(sha256sum "$MAPPER" | cut -d' ' -f1)" == "$EXPECTED_MAPPER_SHA" ]]
sha256sum "$CODE" "$CONFIG" "$MAPPER" >"$ROOT/pinned-inputs.sha256"
cat >"$ROOT/metadata.txt" <<EOF
started_at_utc=$(date -u +%FT%TZ)
objective=pure_teacher_forced_kv_mse
label=z_target-z_ridge
prediction=z_ridge+NN(z_ridge)
rank=8
lr=3e-4
steps=120
kv_mse_steps=120
train_samples=128
validation_samples=32
rollout_validation_steps=32
seed=20260816
EOF

"$PY" -m router.research.real_kv_transfer.residual_rollout \
  --config "$CONFIG" \
  --mapper "$MAPPER" \
  --output-dir "$ROOT/run" \
  --base-mode ridge \
  --residual-kind linear \
  --rank 8 \
  --train-samples 128 \
  --val-samples 32 \
  --final-samples 0 \
  --steps 120 \
  --kv-warmup-steps 120 \
  --rollout-steps 32 \
  --lr 3e-4 \
  --lr-schedule cosine \
  --min-lr 3e-5 \
  --warmup-steps 12 \
  --weight-decay 0 \
  --batch-size 4 \
  --residual-scale 1 \
  --max-seq-len 256 \
  --eval-every 20 \
  --save-every 20 \
  --seed 20260816 \
  --source-device cuda:0 \
  --target-device cuda:1 \
  --dtype bfloat16 \
  --local-files-only \
  >>"$ROOT/console.log" 2>&1

touch "$ROOT/COMPLETE"
