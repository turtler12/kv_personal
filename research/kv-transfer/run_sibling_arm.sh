#!/usr/bin/env bash
# Run one frozen Qwen3 sibling arm and preserve stage-by-stage evidence.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="${1:-}"
RUN_DIR="${2:-}"
GPU="${3:-}"

if [[ -z "$CONFIG" || -z "$RUN_DIR" || ! "$GPU" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 CONFIG RUN_DIR GPU_INDEX" >&2
  exit 2
fi
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/diagnostics"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT/research${PYTHONPATH:+:$PYTHONPATH}"
export KV_TRANSFER_ROOT="$(dirname "$RUN_DIR")"
PYTHON_BIN="${KV_TRANSFER_PYTHON:-$ROOT/research/kv-transfer/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Locked environment missing: $PYTHON_BIN (run 'uv sync --frozen' in research/kv-transfer)" >&2
  exit 2
fi
PY=("$PYTHON_BIN")
LEDGER="$RUN_DIR/logs/stage-ledger.jsonl"
CONSOLE="$RUN_DIR/logs/console.log"

exec > >(tee -a "$CONSOLE") 2>&1

ledger() {
  local stage="$1"
  local status="$2"
  local detail="${3:-}"
  "${PY[@]}" - "$LEDGER" "$stage" "$status" "$detail" <<'PY'
import datetime, json, pathlib, sys
path = pathlib.Path(sys.argv[1])
row = {
    "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "stage": sys.argv[2],
    "status": sys.argv[3],
    "detail": sys.argv[4],
}
with path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
PY
}

stage_passed() {
  local path="$RUN_DIR/stages/$1.json"
  [[ -f "$path" ]] || return 1
  "${PY[@]}" - "$path" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("passed") is True else 1)
PY
}

evaluation_complete() {
  [[ -f "$RUN_DIR/evaluation.json" && -f "$RUN_DIR/evaluation/progress.json" ]] || return 1
  "${PY[@]}" - "$RUN_DIR/evaluation/progress.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("status") == "complete" else 1)
PY
}

run_stage() {
  local stage="$1"
  if stage_passed "$stage"; then
    ledger "$stage" "skipped" "existing passed artifact"
    echo "= skip completed stage: $stage"
    return 0
  fi
  ledger "$stage" "started" ""
  set +e
  "${PY[@]}" -m router.research.real_kv_transfer \
    --config "$CONFIG" --run-dir "$RUN_DIR" --json "$stage"
  local rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    ledger "$stage" "passed" ""
  else
    ledger "$stage" "failed" "exit_code=$rc"
    return "$rc"
  fi
}

write_checksums() {
  (
    cd "$RUN_DIR"
    find . -type f \
      ! -path './captures/*' \
      ! -path './logs/console.log' \
      ! -path './logs/stage-ledger.jsonl' \
      ! -path './launcher.log' \
      ! -path './campaign.pid' \
      ! -name 'SHA256SUMS.intermediate' \
      -print0 | sort -z | xargs -0 sha256sum
  ) > "$RUN_DIR/logs/SHA256SUMS.intermediate"
}

ledger campaign started "gpu=$GPU config=$CONFIG"
FROZEN_INPUTS="$RUN_DIR/logs/frozen-inputs.json"
if [[ -f "$FROZEN_INPUTS" ]]; then
  FROZEN_INPUTS="$RUN_DIR/logs/frozen-inputs-resume.json"
fi
"${PY[@]}" - "$CONFIG" "$FROZEN_INPUTS" "$ROOT/configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json" <<'PY'
import hashlib, json, pathlib, sys
config, output, protocol = map(pathlib.Path, sys.argv[1:])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
payload = {
    "config_path": str(config),
    "config_sha256": digest(config),
    "protocol_path": str(protocol),
    "protocol_sha256": digest(protocol),
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

for stage in doctor stage0 smoke controls capture fit; do
  run_stage "$stage"
  write_checksums
 done

# A failed quality gate is a scientific result if evaluation.json was completed.
if evaluation_complete; then
  evaluation_rc=0
  ledger evaluate skipped "existing complete evaluation artifacts"
else
  ledger evaluate started "quality failure is nonfatal when evaluation.json is complete"
  set +e
  "${PY[@]}" -m router.research.real_kv_transfer \
    --config "$CONFIG" --run-dir "$RUN_DIR" --json evaluate
  evaluation_rc=$?
  set -e
  if evaluation_complete; then
    ledger evaluate complete "exit_code=$evaluation_rc"
  else
    ledger evaluate failed "exit_code=$evaluation_rc and evaluation artifacts incomplete"
    exit "$evaluation_rc"
  fi
fi
write_checksums

SELECTED_K="$("${PY[@]}" - "$RUN_DIR/fit/selection.json" <<'PY'
import json, sys
print(int(json.load(open(sys.argv[1], encoding="utf-8"))["selected_k"]))
PY
)"
ledger forced_replay started "selected_k=$SELECTED_K"
"${PY[@]}" -m router.research.real_kv_transfer.diagnostic_execution replay \
  --config "$CONFIG" \
  --run-dir "$RUN_DIR" \
  --output "$RUN_DIR/diagnostics/k-replay.json" \
  --count 28 \
  --chunk-offset 0 \
  --dataset-split validation \
  --baseline-k "$SELECTED_K" \
  --oracle-checkpoints 1 8 32 \
  --rollout-tokens 64
ledger forced_replay complete "selected_k=$SELECTED_K"

ledger strict_kl32_gate started "direct_vs_mapped selected_k=$SELECTED_K"
"${PY[@]}" -m router.research.real_kv_transfer.diagnostic_execution strict-gate \
  --config "$CONFIG" \
  --run-dir "$RUN_DIR" \
  --output "$RUN_DIR/diagnostics/strict-kl32-gate.json" \
  --count 28 \
  --chunk-offset 0 \
  --dataset-split validation \
  --mapper-k "$SELECTED_K" \
  --rollout-tokens 64 \
  --guard-kl32 0.05 \
  --recovery-threshold 0.8
ledger strict_kl32_gate complete "selected_k=$SELECTED_K"

"${PY[@]}" -m router.research.real_kv_transfer.diagnostic_report \
  --replay-json "$RUN_DIR/diagnostics/k-replay.json" \
  --output-json "$RUN_DIR/diagnostics/report.json" \
  --output-markdown "$RUN_DIR/diagnostics/report.md"
ledger diagnostic_report complete ""
write_checksums
ledger campaign complete "evaluation_exit_code=$evaluation_rc selected_k=$SELECTED_K"
echo "Sibling campaign arm complete: $RUN_DIR"
