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
TRAIN="$CAMPAIGN/long-gated-r8-seed20261022"
export HF_HOME=/home/ubuntu/hf
export HF_HUB_CACHE=/home/ubuntu/hf/hub
export HF_DATASETS_CACHE=/home/ubuntu/hf/datasets
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$WORKTREE/research:$WORKTREE"

CHECKPOINT="$($PY - "$TRAIN" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines() if line.strip()]
vals = [row for row in rows if row.get("split") == "val"]
if not vals:
    raise SystemExit("no validation checkpoints")
best = min(vals, key=lambda row: (float(row["native_8b_kl"]), -float(row.get("top1", 0.0)), int(row["step"])))
path = root / f"checkpoint-step-{int(best['step']):05d}.pt"
if not path.exists():
    raise SystemExit(f"missing {path}")
print(path)
PY
)"
echo "Selected checkpoint: $CHECKPOINT"

SELECTION="$CAMPAIGN/long-selection-eval"
mkdir -p "$SELECTION"
printf '%s\n' "$CHECKPOINT" > "$SELECTION/selected_checkpoint.txt"
CUDA_VISIBLE_DEVICES=0,1 "$PY" -u "$WRAPPER" \
  --samples-jsonl "$SAMPLES" --config "$CONFIG" --mapper "$MAPPER" \
  --output-dir "$SELECTION" --base-mode direct --feature-mode base \
  --residual-kind gated --rank 8 --sample-offset 0 --train-samples 128 \
  --val-samples 32 --final-samples 0 --steps 64 --rollout-steps 32 \
  --lr 0.0003 --batch-size 2 --residual-scales 0 0.25 0.5 0.75 1.0 \
  --objective native_8b_kl --max-seq-len 512 --seed 20261022 \
  --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 \
  --local-files-only --eval-only --checkpoint "$CHECKPOINT" \
  2>&1 | tee "$SELECTION/eval.log"

SCALE="$($PY - "$SELECTION/selection_summary.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["residual_scale"])
PY
)"
echo "Selected residual scale: $SCALE"
printf '%s\n' "$SCALE" > "$SELECTION/selected_scale.txt"

FRESH="$CAMPAIGN/fresh-code-eval"
LOOKUP="$CAMPAIGN/fresh-lookup-eval"
mkdir -p "$FRESH" "$LOOKUP"

CUDA_VISIBLE_DEVICES=0,1 "$PY" -u "$WRAPPER" \
  --samples-jsonl "$SAMPLES" --config "$CONFIG" --mapper "$MAPPER" \
  --output-dir "$FRESH" --base-mode direct --feature-mode base \
  --residual-kind gated --rank 8 --sample-offset 255 --train-samples 1 \
  --val-samples 32 --final-samples 0 --steps 64 --rollout-steps 32 \
  --lr 0.0003 --batch-size 1 --residual-scales 0 "$SCALE" \
  --objective native_8b_kl --max-seq-len 512 --seed 20261022 \
  --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 \
  --local-files-only --eval-only --checkpoint "$CHECKPOINT" \
  2>&1 | tee "$FRESH/eval.log" &
fresh_pid=$!

CUDA_VISIBLE_DEVICES=2,3 "$PY" -u "$ROOT/run_instruct_coder_residual_lookup.py" \
  --cache-dir /home/ubuntu/hf/hub --checkpoint "$CHECKPOINT" \
  --output "$LOOKUP" --repo "$WORKTREE" --eval-count 24 --records 64 \
  --seed 20261024 --scales 0 "$SCALE" \
  2>&1 | tee "$LOOKUP/eval.log" &
lookup_pid=$!

wait "$fresh_pid"
wait "$lookup_pid"
echo "All long-run evaluations complete"
