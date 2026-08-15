#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash research/kv-transfer/run_residual_rollout.sh \
#     --mapper results/path/to/mapper.json --steps 200 --rank 8

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}/research/kv-transfer"

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

uv run python -m router.research.real_kv_transfer.residual_rollout \
  --config "${REPO_ROOT}/configs/kv-transfer/qwen3-0p6b-to-1p7b-k4.yaml" \
  --output-dir "${REPO_ROOT}/results/real-kv-residual-rollout" \
  "$@"
