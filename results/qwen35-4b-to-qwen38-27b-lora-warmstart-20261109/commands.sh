#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=0,1
: "${SOURCE_MODEL:?set SOURCE_MODEL to a pinned Qwen3.5-4B snapshot or ID}"
: "${SOURCE_REVISION:?set SOURCE_REVISION to an immutable revision}"
: "${TARGET_MODEL:?set TARGET_MODEL to a pinned Qwen3.8-27B snapshot or ID}"
: "${TARGET_REVISION:?set TARGET_REVISION to an immutable revision}"
: "${GENERAL_MAPPER:?set GENERAL_MAPPER to the frozen general mapper checkpoint}"

python -m experiment.data --output-dir data --train-size 2048 --heldout-size 512 --seed 20261109

# Full BF16 weights are replicated once per H100 by DDP. Only rank-16 attention
# projection adapters and their optimizer states are trainable.
accelerate launch --config_file config/accelerate-2xh100.yaml -m experiment.train_lora \
  --model "$TARGET_MODEL" --revision "$TARGET_REVISION" --train data/train.jsonl \
  --output-dir artifacts/lora --rank 16 --alpha 32 --micro-batch 1 \
  --gradient-accumulation 16 --seed 20261109

python -m experiment.train_mapper \
  --source-model "$SOURCE_MODEL" --source-revision "$SOURCE_REVISION" \
  --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" \
  --target-lora artifacts/lora/adapter-final --train data/train.jsonl \
  --init general --general-checkpoint "$GENERAL_MAPPER" \
  --output artifacts/mapper-warmstart.pt --seed 20261109

python -m experiment.train_mapper \
  --source-model "$SOURCE_MODEL" --source-revision "$SOURCE_REVISION" \
  --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" \
  --target-lora artifacts/lora/adapter-final --train data/train.jsonl \
  --init scratch --output artifacts/mapper-scratch.pt --seed 20261109

mkdir -p predictions metrics
python -m experiment.infer --arm base_target --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" --data data/heldout.jsonl --output predictions/base_target.jsonl
python -m experiment.infer --arm lora_target --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" --target-lora artifacts/lora/adapter-final --data data/heldout.jsonl --output predictions/lora_target.jsonl
python -m experiment.infer --arm general_mapper --source-model "$SOURCE_MODEL" --source-revision "$SOURCE_REVISION" --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" --target-lora artifacts/lora/adapter-final --mapper "$GENERAL_MAPPER" --data data/heldout.jsonl --output predictions/general_mapper.jsonl
python -m experiment.infer --arm warmstart_mapper --source-model "$SOURCE_MODEL" --source-revision "$SOURCE_REVISION" --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" --target-lora artifacts/lora/adapter-final --mapper artifacts/mapper-warmstart.pt --data data/heldout.jsonl --output predictions/warmstart_mapper.jsonl
python -m experiment.infer --arm scratch_mapper --source-model "$SOURCE_MODEL" --source-revision "$SOURCE_REVISION" --target-model "$TARGET_MODEL" --target-revision "$TARGET_REVISION" --target-lora artifacts/lora/adapter-final --mapper artifacts/mapper-scratch.pt --data data/heldout.jsonl --output predictions/scratch_mapper.jsonl
python -m experiment.evaluate --gold data/heldout.jsonl --predictions-dir predictions --output metrics/exact-match.json
python -m experiment.checksums --root . --output SHA256SUMS

