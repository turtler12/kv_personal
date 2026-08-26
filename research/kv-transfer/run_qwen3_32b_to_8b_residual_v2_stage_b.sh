#!/usr/bin/env bash
set -euo pipefail

# Frozen Stage-B runner for the two candidates selected without end-task access.
ROOT="${ROOT:-$PWD}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/kv-transfer/qwen3-32b-to-8b-residual-v2-20260825}"
STAGE_ROOT="$RESULT_ROOT/stage-b"
PRIMARY_MANIFEST="$RESULT_ROOT/stage-b-training_and_primary_validation-frozen-inputs.json"
SECOND_MANIFEST="$RESULT_ROOT/stage-b-second_untouched_validation-frozen-inputs.json"
CONFIG="${CONFIG:-$ROOT/configs/kv-transfer/qwen3-32b-to-8b.yaml}"
MAPPER="${MAPPER:-$ROOT/artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors}"
EXPECTED_MAPPER_SHA="be9a8e38244f046b334197351dbde0efe58d6baa27cfd13b2e6a9efca7564dca"
EXPECTED_PRIMARY_SHA="69398e20fa3ea2a0060709affd90edeaca8e513550e4e8aca5347058ff6db028"
EXPECTED_SECOND_SHA="e7c4e8df81ce028a938c8605b980fb22a2ae9e533d4fcf9dbc600bdb38251d36"
SEED=20260815

cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$ROOT/research"
mkdir -p "$STAGE_ROOT"

progress() {
  printf 'JCODE_PROGRESS {"event":"%s","arm":"%s","detail":"%s","utc":"%s"}\n' \
    "$1" "${2:-}" "${3:-}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
fail() { progress failed "${1:-stage-b}" "${2:-unspecified}"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

[[ -f "$CONFIG" && -f "$MAPPER" && -f "$PRIMARY_MANIFEST" && -f "$SECOND_MANIFEST" ]] \
  || fail preflight missing_input
[[ "$(sha "$MAPPER")" == "$EXPECTED_MAPPER_SHA" ]] || fail preflight mapper_checksum_mismatch
[[ "$(sha "$PRIMARY_MANIFEST")" == "$EXPECTED_PRIMARY_SHA" ]] || fail preflight primary_manifest_checksum_mismatch
[[ "$(sha "$SECOND_MANIFEST")" == "$EXPECTED_SECOND_SHA" ]] || fail preflight second_manifest_checksum_mismatch

python3 - "$PRIMARY_MANIFEST" "$SECOND_MANIFEST" <<'PY'
import json, sys
p, s = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
assert (p["sample_offset"], p["train_samples"], p["validation_samples"], p["max_seq_len"]) == (21000, 128, 32, 256)
assert (s["sample_offset"], s["train_samples"], s["validation_samples"], s["max_seq_len"]) == (22000, 1, 32, 256)
assert p["stage_a_token_overlap"] == s["stage_a_token_overlap"] == 0
assert p["prior_window_token_overlap"] == s["prior_window_token_overlap"] == 0
assert not set(p["train"] + p["validation"]) & set(s["train"] + s["validation"])
PY

nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader > "$STAGE_ROOT/gpu-before.csv"

BASE=(
  uv run --project research/kv-transfer --locked python
  -m router.research.real_kv_transfer.residual_rollout
  --config "$CONFIG" --mapper "$MAPPER" --base-mode ridge
  --final-samples 0 --max-seq-len 256 --steps 120 --rollout-steps 32
  --lr 3e-4 --lr-schedule cosine --min-lr 3e-5 --warmup-steps 12
  --kv-warmup-steps 12 --weight-decay 0 --eval-every 40 --save-every 40
  --seed "$SEED" --source-device cuda:0 --target-device cuda:1 --local-files-only
)

verify_manifest() {
  local frozen="$1" generated="$2"
  python3 - "$frozen" "$generated" <<'PY'
import json, sys
frozen, generated = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
assert generated["sample_offset"] == frozen["sample_offset"]
assert generated["train"] == frozen["train"]
assert generated["validation"] == frozen["validation"]
PY
}

run_candidate() {
  local arm="$1" feature="$2" rank="$3"
  local arm_dir="$STAGE_ROOT/$arm"
  local primary_eval="$arm_dir/primary-scale-eval"
  local second_eval="$arm_dir/second-untouched-scale-eval"
  if [[ -f "$arm_dir/.complete" ]]; then progress skipped "$arm" already_complete; return; fi
  [[ ! -e "$arm_dir" ]] || fail "$arm" partial_output_exists
  mkdir -p "$arm_dir"

  progress training_started "$arm" "fresh_ridge_identity,feature=$feature,rank=$rank"
  local started="$(date +%s)"
  "${BASE[@]}" --output-dir "$arm_dir" --sample-offset 21000 \
    --train-samples 128 --val-samples 32 --batch-size 2 \
    --feature-mode "$feature" --residual-kind mlp --rank "$rank" \
    --objective source_32b_teacher_kl --native-8b-anchor-weight 0.25 --no-resume \
    2>&1 | tee "$arm_dir/train.log"
  local finished="$(date +%s)"
  printf '{"elapsed_seconds":%d}\n' "$((finished-started))" > "$arm_dir/train-timing.json"
  [[ -f "$arm_dir/checkpoint.pt" ]] || fail "$arm" missing_checkpoint
  verify_manifest "$PRIMARY_MANIFEST" "$arm_dir/sample_manifest.json"

  progress evaluation_started "$arm" primary_scales_0.5_1.0
  mkdir -p "$primary_eval"
  "${BASE[@]}" --output-dir "$primary_eval" --sample-offset 21000 \
    --train-samples 128 --val-samples 32 --batch-size 2 \
    --feature-mode "$feature" --residual-kind mlp --rank "$rank" \
    --objective source_32b_teacher_kl --native-8b-anchor-weight 0.25 \
    --checkpoint "$arm_dir/checkpoint.pt" --eval-only --residual-scales 0.5 1.0 \
    2>&1 | tee "$primary_eval/eval.log"
  verify_manifest "$PRIMARY_MANIFEST" "$primary_eval/sample_manifest.json"

  progress evaluation_started "$arm" second_untouched_scales_0.5_1.0
  mkdir -p "$second_eval"
  "${BASE[@]}" --output-dir "$second_eval" --sample-offset 22000 \
    --train-samples 1 --val-samples 32 --batch-size 1 \
    --feature-mode "$feature" --residual-kind mlp --rank "$rank" \
    --objective source_32b_teacher_kl --native-8b-anchor-weight 0.25 \
    --checkpoint "$arm_dir/checkpoint.pt" --eval-only --residual-scales 0.5 1.0 \
    2>&1 | tee "$second_eval/eval.log"
  verify_manifest "$SECOND_MANIFEST" "$second_eval/sample_manifest.json"
  touch "$arm_dir/.complete"
  progress arm_completed "$arm" "elapsed_seconds=$((finished-started))"
}

progress stage_started stage-b two_promoted_candidates
run_candidate B1-A6-r16-base base 16
run_candidate B2-A5-r8-source-base source_base 8
nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader > "$STAGE_ROOT/gpu-after.csv"
touch "$STAGE_ROOT/.complete"
progress stage_completed stage-b all_candidates_complete
