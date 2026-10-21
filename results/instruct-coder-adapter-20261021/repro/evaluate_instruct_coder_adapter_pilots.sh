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
export HF_HOME=/home/ubuntu/hf
export HF_HUB_CACHE=/home/ubuntu/hf/hub
export HF_DATASETS_CACHE=/home/ubuntu/hf/datasets
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$WORKTREE/research:$WORKTREE"

pick_checkpoint() {
  "$PY" - "$1" <<'PY'
import json, pathlib, sys
arm = pathlib.Path(sys.argv[1])
rows = [json.loads(line) for line in (arm / "metrics.jsonl").read_text().splitlines() if line.strip()]
vals = [row for row in rows if row.get("split") == "val"]
if not vals:
    raise SystemExit(f"no validation rows in {arm}")
best = min(vals, key=lambda row: (float(row["native_8b_kl"]), -float(row.get("top1", 0.0)), int(row["step"])))
path = arm / f"checkpoint-step-{int(best['step']):05d}.pt"
if not path.exists():
    raise SystemExit(f"missing {path}")
print(path)
PY
}

run_eval() {
  local gpus="$1" name="$2" base="$3" kind="$4" rank="$5"
  local arm="$CAMPAIGN/pilots/$name"
  local checkpoint
  checkpoint="$(pick_checkpoint "$arm")"
  local out="$CAMPAIGN/pilot-eval/$name"
  mkdir -p "$out"
  printf '%s\n' "$checkpoint" > "$out/selected_checkpoint.txt"
  echo "[$(date -u +%FT%TZ)] EVAL $name checkpoint=$checkpoint GPUs=$gpus"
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
    --batch-size 1 \
    --residual-scales 0 0.5 1.0 \
    --objective native_8b_kl \
    --max-seq-len 256 \
    --seed 20261021 \
    --source-device cuda:0 \
    --target-device cuda:1 \
    --dtype bfloat16 \
    --local-files-only \
    --eval-only \
    --checkpoint "$checkpoint" 2>&1 | tee "$out/eval.log"
}

run_eval 0,1 direct-linear-r8 direct linear 8 & p1=$!
run_eval 2,3 direct-linear-r16 direct linear 16 & p2=$!
wait "$p1"; wait "$p2"
run_eval 0,1 direct-gated-r8 direct gated 8 & p3=$!
run_eval 2,3 ridge-linear-r8 ridge linear 8 & p4=$!
wait "$p3"; wait "$p4"

echo "[$(date -u +%FT%TZ)] ALL PILOT EVALUATIONS DONE"
