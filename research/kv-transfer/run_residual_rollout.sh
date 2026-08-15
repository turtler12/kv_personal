#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   CUDA_VISIBLE_DEVICES=1 bash research/kv-transfer/run_residual_rollout.sh \
#     --mapper /home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking/fit/mapper-k8.safetensors \
#     --steps 200 --rank 8

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}/research/kv-transfer"

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

PYTHON_BIN="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing experiment Python: ${PYTHON_BIN}" >&2
  exit 2
fi

"${PYTHON_BIN}" -m router.research.real_kv_transfer.residual_rollout \
  --config "${REPO_ROOT}/configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml" \
  --output-dir "${REPO_ROOT}/results/real-kv-residual-rollout" \
  "$@"
