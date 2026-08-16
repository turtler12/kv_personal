#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
CONFIG="${RIDGE_QUADRATIC_CONFIG:-${REPO_ROOT}/configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml}"
PROTOCOL="${RIDGE_QUADRATIC_PROTOCOL:-${REPO_ROOT}/configs/kv-transfer/qwen3-4b-instruct-to-thinking-ridge-quadratic-residual-protocol.json}"
MAPPER="${RIDGE_QUADRATIC_MAPPER:-/home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking/fit/mapper-k8.safetensors}"
OUTPUT_ROOT="${1:?usage: run_ridge_quadratic_residual_campaign.sh OUTPUT_ROOT}"
GPU_A="${RIDGE_QUADRATIC_GPU_A:-0}"
GPU_B="${RIDGE_QUADRATIC_GPU_B:-1}"

if [[ -n "${RIDGE_QUADRATIC_CODE_COMMIT:-}" ]]; then
  CODE_COMMIT="${RIDGE_QUADRATIC_CODE_COMMIT}"
elif git -C "${REPO_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
  CODE_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
else
  echo "Set RIDGE_QUADRATIC_CODE_COMMIT when running from an exported checkout" >&2
  exit 2
fi

if [[ -e "${OUTPUT_ROOT}" ]]; then
  echo "Refusing to overwrite existing output root: ${OUTPUT_ROOT}" >&2
  exit 2
fi
for path in "${PYTHON_BIN}" "${CONFIG}" "${PROTOCOL}" "${MAPPER}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 2
  fi
done
EXPECTED_MAPPER_SHA="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["scope"]["ridge_mapper_sha256"])' "${PROTOCOL}")"
ACTUAL_MAPPER_SHA="$(sha256sum "${MAPPER}" | cut -d' ' -f1)"
if [[ "${ACTUAL_MAPPER_SHA}" != "${EXPECTED_MAPPER_SHA}" ]]; then
  echo "Mapper SHA-256 does not match the frozen protocol" >&2
  exit 2
fi

mkdir -p "${OUTPUT_ROOT}/pilots" "${OUTPUT_ROOT}/repro"
cp "${CONFIG}" "${OUTPUT_ROOT}/repro/config.yaml"
cp "${PROTOCOL}" "${OUTPUT_ROOT}/repro/protocol.json"
printf '%s\n' "${CODE_COMMIT}" >"${OUTPUT_ROOT}/repro/code-commit.txt"
sha256sum "${CONFIG}" "${PROTOCOL}" "${MAPPER}" >"${OUTPUT_ROOT}/repro/frozen-inputs.sha256"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader \
  >"${OUTPUT_ROOT}/repro/gpu-inventory.csv"

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

run_pilot() {
  local gpu="$1"
  local rank="$2"
  local lr="$3"
  local label="rank${rank}-lr${lr}"
  local out="${OUTPUT_ROOT}/pilots/${label}"
  mkdir -p "${out}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    -m router.research.real_kv_transfer.residual_rollout \
    --config "${CONFIG}" \
    --mapper "${MAPPER}" \
    --output-dir "${out}" \
    --base-mode ridge \
    --residual-kind quadratic \
    --rank "${rank}" \
    --lr "${lr}" \
    --weight-decay 1e-5 \
    --train-samples 32 \
    --val-samples 4 \
    --final-samples 0 \
    --steps 40 \
    --rollout-steps 32 \
    --max-seq-len 256 \
    --eval-every 10 \
    --save-every 10 \
    --no-resume \
    2>&1 | tee "${out}/console.log"
}

run_wave() {
  local rank="$1"
  if [[ "${GPU_A}" == "${GPU_B}" ]]; then
    run_pilot "${GPU_A}" "${rank}" 3e-4
    run_pilot "${GPU_B}" "${rank}" 1e-3
    return
  fi
  run_pilot "${GPU_A}" "${rank}" 3e-4 &
  local first=$!
  run_pilot "${GPU_B}" "${rank}" 1e-3 &
  local second=$!
  wait "${first}"
  wait "${second}"
}

run_wave 2
run_wave 8
run_wave 32

"${PYTHON_BIN}" - "${OUTPUT_ROOT}" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted((root / "pilots").glob("*/selection_summary.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    label = path.parent.name
    rows.append(
        {
            "path": str(path.relative_to(root)),
            "rank": int(payload["rank"]),
            "learning_rate": float(label.split("-lr", 1)[1]),
            "validation_kl32": float(payload["validation_kl32"]),
            "validation_top1": float(payload["validation_top1"]),
        }
    )
if len(rows) != 6:
    raise SystemExit(f"expected six complete pilots, found {len(rows)}")
best_kl = min(row["validation_kl32"] for row in rows)
eligible = [row for row in rows if row["validation_kl32"] <= best_kl + 1e-6]
eligible.sort(key=lambda row: (row["rank"], row["learning_rate"]))
selected = eligible[0]
rows.sort(key=lambda row: (row["validation_kl32"], row["rank"], row["learning_rate"]))
selection = {
    "schema_version": "kv-transfer-ridge-quadratic-pilot-selection/v1",
    "selection_rule": "lowest step-40 validation KL32; within 1e-6 choose lower rank, then lower learning rate",
    "selected": selected,
    "candidates": rows,
}
(root / "pilot-selection.json").write_text(
    json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(selected, sort_keys=True))
PY

SELECTED_RANK="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["rank"])' "${OUTPUT_ROOT}/pilot-selection.json")"
SELECTED_LR="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["learning_rate"])' "${OUTPUT_ROOT}/pilot-selection.json")"
FINAL_OUT="${OUTPUT_ROOT}/final-rank${SELECTED_RANK}-lr${SELECTED_LR}"
mkdir -p "${FINAL_OUT}"
CUDA_VISIBLE_DEVICES="${GPU_A}" "${PYTHON_BIN}" \
  -m router.research.real_kv_transfer.residual_rollout \
  --config "${CONFIG}" \
  --mapper "${MAPPER}" \
  --output-dir "${FINAL_OUT}" \
  --base-mode ridge \
  --residual-kind quadratic \
  --rank "${SELECTED_RANK}" \
  --lr "${SELECTED_LR}" \
  --weight-decay 1e-5 \
  --train-samples 64 \
  --val-samples 16 \
  --final-samples 28 \
  --final-chunk-offset 28 \
  --steps 200 \
  --rollout-steps 32 \
  --max-seq-len 256 \
  --eval-every 25 \
  --save-every 25 \
  --no-resume \
  2>&1 | tee "${FINAL_OUT}/console.log"

find "${OUTPUT_ROOT}" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUTPUT_ROOT}/SHA256SUMS"
