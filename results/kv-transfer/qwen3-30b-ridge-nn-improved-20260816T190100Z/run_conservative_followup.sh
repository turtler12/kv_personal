#!/usr/bin/env bash
set -euo pipefail

REPO=/home/ubuntu/kv_cache
CAMPAIGN=/home/ubuntu/kv-runs/qwen3-30b-ridge-nn-improved-20260816T190100Z
ROOT="$CAMPAIGN/conservative-scale-followup"
BASE=/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z
CONFIG="$REPO/configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml"
MAPPER="$BASE/ridge/fit/mapper-k1.safetensors"
PY="$REPO/research/kv-transfer/.venv/bin/python"
SOURCE="$CAMPAIGN/grid/r8-lr3e-4/checkpoint-step-00080.pt"
SCALE=0.5
export PYTHONPATH="$REPO/research:${PYTHONPATH:-}"
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
cd "$REPO/research/kv-transfer"
mkdir -p "$ROOT/best-model"

complete_json() {
  local path="$1"
  [ -f "$path" ] && python3 - "$path" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get("status") == "complete" else 1)
PY
}

log() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$ROOT/followup.log"
}

if [ ! -f "$ROOT/best-model/checkpoint.pt" ]; then
  "$PY" - "$SOURCE" "$ROOT/best-model/checkpoint.pt" "$SCALE" <<'PY'
import json, sys
from pathlib import Path
import torch
from router.research.real_kv_transfer.residual_rollout import checkpoint_with_residual_scale
src, dst, scale = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
meta = checkpoint_with_residual_scale(src, dst, scale=scale, torch=torch)
dst.with_name("checkpoint_metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
PY
fi

cat > "$ROOT/protocol.json" <<'JSON'
{
  "candidate": "rank8-lr3e-4-step80",
  "residual_scale": 0.5,
  "selection_basis": "validation-only conservative rule: among candidates with paired 95% upper bound below zero, prefer greater sample win rate, then lower mean KL32",
  "validation_ridge_kl32": 0.011771678924560547,
  "validation_residual_kl32": 0.011017322540283203,
  "validation_delta_kl32": -0.0007543563842773438,
  "validation_delta_kl32_se": 0.00020571195775202837,
  "validation_better_worse_ties": [24, 7, 1],
  "development_offsets": [0, 28],
  "fresh_acceptance_offsets": [56, 84],
  "acceptance_rule": "residual mean KL32 below paired ridge at both fresh offsets; report paired uncertainty without claiming significance unless both 95% upper bounds are below zero"
}
JSON

run_final() {
  local offset="$1" class="$2"
  local out="$ROOT/${class}-offset${offset}"
  if complete_json "$out/progress.json"; then
    log "SKIP class=$class offset=$offset already complete"
    return
  fi
  mkdir -p "$out"
  cp "$ROOT/best-model/checkpoint.pt" "$out/checkpoint.pt"
  log "START class=$class offset=$offset rank=8 step=80 scale=$SCALE"
  "$PY" -m router.research.real_kv_transfer.residual_rollout \
    --config "$CONFIG" --mapper "$MAPPER" --output-dir "$out" \
    --base-mode ridge --residual-kind linear --rank 8 \
    --train-samples 128 --val-samples 32 --final-samples 28 --final-chunk-offset "$offset" \
    --steps 80 --rollout-steps 32 --lr 3e-4 --batch-size 1 \
    --residual-scale "$SCALE" --max-seq-len 256 --eval-every 40 --save-every 20 \
    --seed 20260816 --source-device cuda:0 --target-device cuda:1 \
    --dtype bfloat16 --local-files-only --resume \
    >> "$out/console.log" 2>&1
  log "DONE class=$class offset=$offset"
}

# Offsets 0 and 28 are now diagnostics because their scale-1 results were observed.
run_final 0 development
run_final 28 development
# These offsets remain untouched until the scale-0.5 protocol above is frozen.
run_final 56 acceptance
run_final 84 acceptance

touch "$ROOT/COMPLETE"
log "FOLLOWUP COMPLETE"
