#!/usr/bin/env bash
set -euo pipefail

# Frozen Stage-A runner for the authorized Qwen3-32B -> Qwen3-8B residual-v2 campaign.
# Run from the repository root on a host with two H100s. One process uses cuda:0
# for the source model and cuda:1 for the target model.

ROOT="${ROOT:-$PWD}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/kv-transfer/qwen3-32b-to-8b-residual-v2-20260825}"
STAGE_ROOT="$RESULT_ROOT/stage-a"
FROZEN_MANIFEST="${FROZEN_MANIFEST:-$RESULT_ROOT/stage-a-frozen-inputs.json}"
CONFIG="${CONFIG:-$ROOT/configs/kv-transfer/qwen3-32b-to-8b.yaml}"
MAPPER="${MAPPER:-$ROOT/artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors}"
EXPECTED_MAPPER_SHA="be9a8e38244f046b334197351dbde0efe58d6baa27cfd13b2e6a9efca7564dca"
SEED=20260815

cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$ROOT/research"
mkdir -p "$STAGE_ROOT"

progress() {
  local event="$1"
  local arm="${2:-}"
  local detail="${3:-}"
  printf 'JCODE_PROGRESS {"event":"%s","arm":"%s","detail":"%s","utc":"%s"}\n' \
    "$event" "$arm" "$detail" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

fail() {
  progress failed "${1:-stage-a}" "${2:-unspecified}"
  exit 1
}

[[ -f "$CONFIG" ]] || fail preflight "missing_config"
[[ -f "$MAPPER" ]] || fail preflight "missing_mapper"
[[ -f "$FROZEN_MANIFEST" ]] || fail preflight "missing_frozen_manifest"
actual_mapper_sha="$(sha256sum "$MAPPER" | cut -d' ' -f1)"
[[ "$actual_mapper_sha" == "$EXPECTED_MAPPER_SHA" ]] || fail preflight "mapper_checksum_mismatch"

python3 - "$FROZEN_MANIFEST" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
assert d["sample_offset"] == 20000
assert len(d["samples"]) == 40
assert sum(x["split"] == "train" for x in d["samples"]) == 32
assert sum(x["split"] == "validation" for x in d["samples"]) == 8
assert d["disjoint_from_mapper"]["content_overlap"] == 0
assert d["disjoint_from_mapper"]["row_overlap"] == 0
assert d["disjoint_from_mapper"]["token_overlap"] == 0
PY

nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader > "$STAGE_ROOT/gpu-before.csv"

COMMON=(
  uv run --project research/kv-transfer --locked python
  -m router.research.real_kv_transfer.residual_rollout
  --config "$CONFIG"
  --mapper "$MAPPER"
  --base-mode ridge
  --sample-offset 20000
  --train-samples 32
  --val-samples 8
  --final-samples 0
  --max-seq-len 128
  --steps 40
  --rollout-steps 32
  --batch-size 1
  --lr 3e-4
  --eval-every 10
  --save-every 40
  --seed "$SEED"
  --source-device cuda:0
  --target-device cuda:1
  --local-files-only
)

verify_manifest() {
  local generated="$1"
  python3 - "$FROZEN_MANIFEST" "$generated" <<'PY'
import json, sys
frozen = json.load(open(sys.argv[1], encoding="utf-8"))
generated = json.load(open(sys.argv[2], encoding="utf-8"))
want_train = [x["token_hash"] for x in frozen["samples"] if x["split"] == "train"]
want_val = [x["token_hash"] for x in frozen["samples"] if x["split"] == "validation"]
assert generated["sample_offset"] == frozen["sample_offset"]
assert generated["train"] == want_train, "training token hashes differ from frozen manifest"
assert generated["validation"] == want_val, "validation token hashes differ from frozen manifest"
PY
}

run_arm() {
  local arm="$1"
  local kind="$2"
  local objective="$3"
  local feature="$4"
  local rank="$5"
  local anchor="$6"
  local arm_dir="$STAGE_ROOT/$arm"
  local eval_dir="$arm_dir/source-teacher-eval"

  if [[ -f "$arm_dir/.complete" ]]; then
    progress skipped "$arm" "already_complete"
    return
  fi
  if [[ -e "$arm_dir" ]]; then
    fail "$arm" "partial_output_exists"
  fi
  mkdir -p "$arm_dir"
  progress training_started "$arm" "kind=$kind,objective=$objective,feature=$feature,rank=$rank,anchor=$anchor"
  local started finished
  started="$(date +%s)"
  "${COMMON[@]}" \
    --output-dir "$arm_dir" \
    --feature-mode "$feature" \
    --residual-kind "$kind" \
    --rank "$rank" \
    --objective "$objective" \
    --native-8b-anchor-weight "$anchor" \
    --no-resume \
    2>&1 | tee "$arm_dir/train.log"
  finished="$(date +%s)"
  printf '{"elapsed_seconds":%d}\n' "$((finished - started))" > "$arm_dir/train-timing.json"
  [[ -f "$arm_dir/checkpoint.pt" ]] || fail "$arm" "missing_checkpoint"
  verify_manifest "$arm_dir/sample_manifest.json"

  # Score every arm against the same large-teacher objective. The evaluator also
  # records native-8B anchor KL and an exact ridge scale-0 paired baseline.
  progress evaluation_started "$arm" "source_teacher_scale_1"
  mkdir -p "$eval_dir"
  "${COMMON[@]}" \
    --output-dir "$eval_dir" \
    --feature-mode "$feature" \
    --residual-kind "$kind" \
    --rank "$rank" \
    --objective source_32b_teacher_kl \
    --native-8b-anchor-weight 0.25 \
    --checkpoint "$arm_dir/checkpoint.pt" \
    --eval-only \
    --residual-scales 1.0 \
    2>&1 | tee "$eval_dir/eval.log"
  verify_manifest "$eval_dir/sample_manifest.json"
  [[ -f "$eval_dir/validation_scale_sweep.json" ]] || fail "$arm" "missing_scale_sweep"
  touch "$arm_dir/.complete"
  progress arm_completed "$arm" "elapsed_seconds=$((finished - started))"
}

progress stage_started stage-a "six_trainable_arms_plus_paired_ridge_baseline"
run_arm A1-linear-native linear native_8b_kl base 8 0.0
run_arm A2-mlp-native mlp native_8b_kl base 8 0.0
run_arm A3-mlp-teacher mlp source_32b_teacher_kl base 8 0.0
run_arm A4-mlp-teacher-anchor mlp source_32b_teacher_kl base 8 0.25
run_arm A5-mlp-teacher-anchor-source-base mlp source_32b_teacher_kl source_base 8 0.25
run_arm A6-mlp-teacher-anchor-r16 mlp source_32b_teacher_kl base 16 0.25

nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader > "$STAGE_ROOT/gpu-after.csv"
touch "$STAGE_ROOT/.complete"
progress stage_completed stage-a "all_arms_complete"
