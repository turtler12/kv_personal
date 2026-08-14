#!/usr/bin/env bash
# Ordered, resumable H100 workflow for the Qwen3 1.7B -> 4B diagnostic phase.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${KV_DIAGNOSTIC_CONFIG:-$ROOT/configs/kv-transfer/qwen3-1p7b-to-4b-diagnostics.yaml}"
RUN_DIR="${1:-}"
PHASE="${2:-all}"
PROFILE="${KV_DIAGNOSTIC_PROFILE:-full}"
DRY_RUN="${KV_DIAGNOSTIC_DRY_RUN:-0}"

if [[ -z "$RUN_DIR" ]] || [[ ! "$PHASE" =~ ^(prepare|replay|interventions|report|all)$ ]]; then
  cat >&2 <<'EOF'
Usage: research/kv-transfer/run_diagnostic_phase.sh RUN_DIR [prepare|replay|interventions|report|all]

Environment:
  KV_DIAGNOSTIC_PROFILE=smoke|full   Cost-conscious staging profile (default: full)
  KV_DIAGNOSTIC_CONFIG=PATH          Override the pinned diagnostic config
  KV_DIAGNOSTIC_DRY_RUN=1            Print commands without executing them
  HF_TOKEN=...                       Optional for Hugging Face downloads
EOF
  exit 2
fi

case "$PROFILE" in
  smoke)
    REPLAY_COUNT="${KV_REPLAY_COUNT:-12}"
    ROLLOUT_TOKENS="${KV_ROLLOUT_TOKENS:-32}"
    ORACLE_CHECKPOINTS="${KV_ORACLE_CHECKPOINTS:-1 8 32}"
    INTERVENTION_COUNT="${KV_INTERVENTION_COUNT:-8}"
    FORCED_SAMPLES="${KV_FORCED_SAMPLES:-4}"
    TOP_SPECS="${KV_TOP_SPECS:-3}"
    ;;
  full)
    # Match the runbook's bounded full experiment. Larger validation sweeps must
    # be requested explicitly after checking the available disjoint chunks.
    REPLAY_COUNT="${KV_REPLAY_COUNT:-48}"
    ROLLOUT_TOKENS="${KV_ROLLOUT_TOKENS:-64}"
    ORACLE_CHECKPOINTS="${KV_ORACLE_CHECKPOINTS:-1 8 32 128}"
    INTERVENTION_COUNT="${KV_INTERVENTION_COUNT:-24}"
    FORCED_SAMPLES="${KV_FORCED_SAMPLES:-12}"
    TOP_SPECS="${KV_TOP_SPECS:-5}"
    ;;
  *)
    echo "KV_DIAGNOSTIC_PROFILE must be smoke or full" >&2
    exit 2
    ;;
esac

REPLAY_OFFSET="${KV_REPLAY_CHUNK_OFFSET:-0}"
# Use a second validation region for causal localization by default.
INTERVENTION_OFFSET="${KV_INTERVENTION_CHUNK_OFFSET:-$((REPLAY_OFFSET + REPLAY_COUNT))}"
BASELINE_K="${KV_BASELINE_K:-24}"
REPLAY_JSON="$RUN_DIR/diagnostics/k-replay.json"
INTERVENTION_JSON="$RUN_DIR/diagnostics/cache-interventions.json"
REPORT_JSON="$RUN_DIR/diagnostics/report.json"
REPORT_MD="$RUN_DIR/diagnostics/report.md"

export PYTHONPATH="$ROOT/research${PYTHONPATH:+:$PYTHONPATH}"
PY=(uv run --project "$ROOT/research/kv-transfer" --locked python)

run() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

stage_passed() {
  local stage="$1"
  local path="$RUN_DIR/stages/$stage.json"
  [[ -f "$path" ]] || return 1
  "${PY[@]}" - "$path" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if payload.get("passed") is True else 1)
PY
}

run_pipeline_stage() {
  local stage="$1"
  if [[ "$DRY_RUN" != "1" ]] && stage_passed "$stage"; then
    echo "= skip completed pipeline stage: $stage"
    return
  fi
  run "${PY[@]}" -m router.research.real_kv_transfer \
    --config "$CONFIG" --run-dir "$RUN_DIR" --json "$stage"
}

prepare() {
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$RUN_DIR/diagnostics"
  fi
  for stage in doctor stage0 smoke controls capture fit; do
    run_pipeline_stage "$stage"
  done

  # This reproduces the already-observed baseline. A quality-gate failure is a
  # measured result, not an orchestration failure, if evaluation.json is complete.
  if [[ "$DRY_RUN" != "1" ]] && [[ -f "$RUN_DIR/evaluation.json" ]]; then
    echo "= skip existing baseline evaluation"
  else
    set +e
    run "${PY[@]}" -m router.research.real_kv_transfer \
      --config "$CONFIG" --run-dir "$RUN_DIR" --json evaluate
    evaluation_rc=$?
    set -e
    if [[ "$DRY_RUN" != "1" ]] && [[ $evaluation_rc -ne 0 ]] && [[ ! -f "$RUN_DIR/evaluation.json" ]]; then
      echo "baseline evaluation failed before producing evaluation.json" >&2
      exit "$evaluation_rc"
    fi
  fi
}

replay() {
  if [[ "$DRY_RUN" != "1" ]]; then
    mkdir -p "$RUN_DIR/diagnostics"
  fi
  # Mapper k=24 is the prior paper-scale choice and therefore the paired baseline.
  # Candidate k values come from the pinned config. Diagnostic data always comes
  # from WikiText validation, never the final/test split.
  # shellcheck disable=SC2206
  local checkpoints=( $ORACLE_CHECKPOINTS )
  run "${PY[@]}" -m router.research.real_kv_transfer.diagnostic_execution replay \
    --config "$CONFIG" --run-dir "$RUN_DIR" --output "$REPLAY_JSON" \
    --count "$REPLAY_COUNT" --chunk-offset "$REPLAY_OFFSET" \
    --dataset-split validation --baseline-k "$BASELINE_K" \
    --rollout-tokens "$ROLLOUT_TOKENS" --oracle-checkpoints "${checkpoints[@]}"
}

interventions() {
  [[ "$DRY_RUN" == "1" || -f "$REPLAY_JSON" ]] || {
    echo "missing replay artifact: $REPLAY_JSON" >&2
    exit 2
  }
  # shellcheck disable=SC2206
  local checkpoints=( $ORACLE_CHECKPOINTS )
  run "${PY[@]}" -m router.research.real_kv_transfer.diagnostic_interventions \
    --config "$CONFIG" --run-dir "$RUN_DIR" --replay "$REPLAY_JSON" \
    --output "$INTERVENTION_JSON" --count "$INTERVENTION_COUNT" \
    --chunk-offset "$INTERVENTION_OFFSET" --dataset-split validation \
    --top-specs "$TOP_SPECS" --forced-samples "$FORCED_SAMPLES" \
    --oracle-checkpoints "${checkpoints[@]}"
}

report() {
  [[ "$DRY_RUN" == "1" || -f "$REPLAY_JSON" ]] || {
    echo "missing replay artifact: $REPLAY_JSON" >&2
    exit 2
  }
  local intervention_args=()
  if [[ "$DRY_RUN" == "1" || -f "$INTERVENTION_JSON" ]]; then
    intervention_args=(--intervention-json "$INTERVENTION_JSON")
  fi
  run "${PY[@]}" -m router.research.real_kv_transfer.diagnostic_report \
    --replay-json "$REPLAY_JSON" "${intervention_args[@]}" \
    --output-json "$REPORT_JSON" --output-markdown "$REPORT_MD"
  echo "Diagnostic narrative: $REPORT_MD"
}

case "$PHASE" in
  prepare) prepare ;;
  replay) replay ;;
  interventions) interventions ;;
  report) report ;;
  all)
    prepare
    replay
    interventions
    report
    ;;
esac
