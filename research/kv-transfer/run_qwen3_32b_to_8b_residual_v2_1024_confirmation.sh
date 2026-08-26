#!/usr/bin/env bash
set -euo pipefail

# Conditional 1024-token confirmation for the Stage-B-selected rank-16 candidate.
ROOT="${ROOT:-$PWD}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/kv-transfer/qwen3-32b-to-8b-residual-v2-20260825}"
OUT="$RESULT_ROOT/stage-b-1024-confirmation/B1-A6-r16-base"
PRIMARY_MANIFEST="$RESULT_ROOT/stage-b-1024-training_and_primary_validation-frozen-inputs.json"
SECOND_MANIFEST="$RESULT_ROOT/stage-b-1024-second_untouched_validation-frozen-inputs.json"
CONFIG="${CONFIG:-$ROOT/configs/kv-transfer/qwen3-32b-to-8b.yaml}"
MAPPER="${MAPPER:-$ROOT/artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors}"
EXPECTED_MAPPER_SHA="be9a8e38244f046b334197351dbde0efe58d6baa27cfd13b2e6a9efca7564dca"
EXPECTED_PRIMARY_SHA="57fc9c5ad423dbf5ad6edcf685098fc2af74836b4ed7f0f81023e5cbfca30a58"
EXPECTED_SECOND_SHA="a2c1a0b8bcc2a677f43e7239a5794d22ffcb761dcf7300ea958ac7baae9dcc1d"

cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$ROOT/research"
progress() { printf 'JCODE_PROGRESS {"event":"%s","detail":"%s","utc":"%s"}\n' "$1" "${2:-}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; }
fail() { progress failed "$1"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

[[ -f "$RESULT_ROOT/stage-b-summary.json" ]] || fail missing_stage_b_summary
python3 - "$RESULT_ROOT/stage-b-summary.json" <<'PY'
import json, sys
s=json.load(open(sys.argv[1], encoding="utf-8"))
assert s["promoted_to_stage_c"] is True
assert s["frozen_primary_selection"] == {"arm":"B1-A6-r16-base","residual_scale":1.0}
PY
[[ "$(sha "$MAPPER")" == "$EXPECTED_MAPPER_SHA" ]] || fail mapper_checksum_mismatch
[[ "$(sha "$PRIMARY_MANIFEST")" == "$EXPECTED_PRIMARY_SHA" ]] || fail primary_manifest_checksum_mismatch
[[ "$(sha "$SECOND_MANIFEST")" == "$EXPECTED_SECOND_SHA" ]] || fail second_manifest_checksum_mismatch
[[ ! -e "$OUT" ]] || fail partial_output_exists
mkdir -p "$OUT"

BASE=(
  uv run --project research/kv-transfer --locked python
  -m router.research.real_kv_transfer.residual_rollout
  --config "$CONFIG" --mapper "$MAPPER" --base-mode ridge
  --feature-mode base --residual-kind mlp --rank 16
  --objective source_32b_teacher_kl --native-8b-anchor-weight 0.25
  --final-samples 0 --max-seq-len 1024 --steps 120 --rollout-steps 32
  --lr 3e-4 --lr-schedule cosine --min-lr 3e-5 --warmup-steps 12
  --kv-warmup-steps 12 --weight-decay 0 --eval-every 40 --save-every 40
  --seed 20260815 --source-device cuda:0 --target-device cuda:1 --local-files-only
)
verify_manifest() {
  python3 - "$1" "$2" <<'PY'
import json, sys
f,g=(json.load(open(p,encoding="utf-8")) for p in sys.argv[1:])
assert g["sample_offset"] == f["sample_offset"]
assert g["train"] == f["train"] and g["validation"] == f["validation"]
PY
}

progress training_started selected_rank16_scale1_batch4
started="$(date +%s)"
"${BASE[@]}" --output-dir "$OUT" --sample-offset 21000 \
  --train-samples 128 --val-samples 32 --batch-size 4 --residual-scale 1.0 --no-resume \
  2>&1 | tee "$OUT/train.log"
finished="$(date +%s)"
printf '{"elapsed_seconds":%d}\n' "$((finished-started))" > "$OUT/train-timing.json"
verify_manifest "$PRIMARY_MANIFEST" "$OUT/sample_manifest.json"
[[ -f "$OUT/checkpoint.pt" ]] || fail missing_checkpoint

progress primary_evaluation_started frozen_scale1
mkdir -p "$OUT/primary-eval"
"${BASE[@]}" --output-dir "$OUT/primary-eval" --sample-offset 21000 \
  --train-samples 128 --val-samples 32 --batch-size 1 --checkpoint "$OUT/checkpoint.pt" \
  --eval-only --residual-scales 1.0 2>&1 | tee "$OUT/primary-eval/eval.log"
verify_manifest "$PRIMARY_MANIFEST" "$OUT/primary-eval/sample_manifest.json"

progress second_untouched_evaluation_started frozen_scale1
mkdir -p "$OUT/second-untouched-eval"
"${BASE[@]}" --output-dir "$OUT/second-untouched-eval" --sample-offset 22000 \
  --train-samples 1 --val-samples 32 --batch-size 1 --checkpoint "$OUT/checkpoint.pt" \
  --eval-only --residual-scales 1.0 2>&1 | tee "$OUT/second-untouched-eval/eval.log"
verify_manifest "$SECOND_MANIFEST" "$OUT/second-untouched-eval/sample_manifest.json"
touch "$OUT/.complete"
progress confirmation_completed "elapsed_seconds=$((finished-started))"
