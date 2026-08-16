#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
CONFIG="${FEATURE_ABLATION_CONFIG:-${REPO_ROOT}/configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml}"
PROTOCOL="${FEATURE_ABLATION_PROTOCOL:-${REPO_ROOT}/configs/kv-transfer/qwen3-4b-residual-feature-ablation-protocol.json}"
PROTOCOL_AMENDMENT="${FEATURE_ABLATION_PROTOCOL_AMENDMENT:-${REPO_ROOT}/configs/kv-transfer/qwen3-4b-residual-feature-ablation-protocol-amendment-001.json}"
MAPPER="${FEATURE_ABLATION_MAPPER:-/home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking/fit/mapper-k8.safetensors}"
OVERLAP_AUDIT="${FEATURE_ABLATION_OVERLAP_AUDIT:-${REPO_ROOT}/results/kv-transfer/qwen3-4b-ridge-quadratic-residual-20260816T020630Z/repro/calibration-overlap-audit.json}"
OUTPUT_ROOT="${1:?usage: run_residual_feature_ablation.sh OUTPUT_ROOT}"
GPU_A="${FEATURE_ABLATION_GPU_A:-0}"
GPU_B="${FEATURE_ABLATION_GPU_B:-1}"

cleanup_background_jobs() {
  local pids
  pids="$(jobs -pr)"
  if [[ -n "${pids}" ]]; then
    kill ${pids} 2>/dev/null || true
    wait ${pids} 2>/dev/null || true
  fi
}
trap cleanup_background_jobs EXIT

for path in "${PYTHON_BIN}" "${CONFIG}" "${PROTOCOL}" "${PROTOCOL_AMENDMENT}" "${MAPPER}" "${OVERLAP_AUDIT}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required input: ${path}" >&2
    exit 2
  fi
done

EXPECTED_MAPPER_SHA="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["scope"]["ridge_mapper_sha256"])' "${PROTOCOL}")"
ACTUAL_MAPPER_SHA="$(sha256sum "${MAPPER}" | cut -d' ' -f1)"
if [[ "${ACTUAL_MAPPER_SHA}" != "${EXPECTED_MAPPER_SHA}" ]]; then
  echo "Mapper SHA-256 does not match frozen protocol" >&2
  exit 2
fi
"${PYTHON_BIN}" - "${OVERLAP_AUDIT}" <<'PY'
import json
import sys

audit = json.load(open(sys.argv[1], encoding="utf-8"))
if int(audit.get("overlap_count", -1)) != 0:
    raise SystemExit("mapper calibration overlaps residual train/validation samples")
if int(audit.get("residual_train_validation_count", 0)) < 36:
    raise SystemExit("overlap audit does not cover this experiment's first 36 samples")
PY

mkdir -p "${OUTPUT_ROOT}/arms" "${OUTPUT_ROOT}/repro"
CURRENT_INPUTS="${OUTPUT_ROOT}/repro/frozen-inputs.current.sha256"
sha256sum \
  "${CONFIG}" \
  "${PROTOCOL}" \
  "${PROTOCOL_AMENDMENT}" \
  "${OVERLAP_AUDIT}" \
  "${MAPPER}" \
  "${REPO_ROOT}/research/router/research/real_kv_transfer/modeling.py" \
  "${REPO_ROOT}/research/router/research/real_kv_transfer/residual_rollout.py" \
  "${REPO_ROOT}/research/kv-transfer/analyze_residual_feature_ablation.py" \
  "${REPO_ROOT}/research/kv-transfer/run_residual_feature_ablation.sh" \
  >"${CURRENT_INPUTS}"
if [[ -f "${OUTPUT_ROOT}/repro/frozen-inputs.sha256" ]] && \
   ! cmp -s "${CURRENT_INPUTS}" "${OUTPUT_ROOT}/repro/frozen-inputs.sha256"; then
  echo "Refusing to resume with changed frozen inputs" >&2
  exit 2
fi
mv -f "${CURRENT_INPUTS}" "${OUTPUT_ROOT}/repro/frozen-inputs.sha256"
cp "${CONFIG}" "${OUTPUT_ROOT}/repro/config.yaml"
cp "${PROTOCOL}" "${OUTPUT_ROOT}/repro/protocol.json"
cp "${PROTOCOL_AMENDMENT}" "${OUTPUT_ROOT}/repro/protocol-amendment-001.json"
cp "${OVERLAP_AUDIT}" "${OUTPUT_ROOT}/repro/calibration-overlap-audit.json"
cp "${REPO_ROOT}/research/kv-transfer/run_residual_feature_ablation.sh" \
  "${OUTPUT_ROOT}/repro/run_residual_feature_ablation.sh"
if [[ -n "${FEATURE_ABLATION_CODE_COMMIT:-}" ]]; then
  printf '%s\n' "${FEATURE_ABLATION_CODE_COMMIT}" >"${OUTPUT_ROOT}/repro/code-commit.txt"
elif git -C "${REPO_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
  git -C "${REPO_ROOT}" rev-parse HEAD >"${OUTPUT_ROOT}/repro/code-commit.txt"
else
  printf '%s\n' "exported-source-no-git-metadata" >"${OUTPUT_ROOT}/repro/code-commit.txt"
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader \
  >"${OUTPUT_ROOT}/repro/gpu-inventory.csv"

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/ubuntu/kv-transfer/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

checkpoint_step() {
  local checkpoint="$1"
  if [[ ! -f "${checkpoint}" ]]; then
    printf '0\n'
    return
  fi
  "${PYTHON_BIN}" - "${checkpoint}" <<'PY'
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu")["step"]))
PY
}

run_arm() {
  local gpu="$1"
  local arm_id="$2"
  local feature_mode="$3"
  local rank="$4"
  local out="${OUTPUT_ROOT}/arms/${arm_id}"
  local log="${out}/console.log"
  mkdir -p "${out}"

  if [[ -f "${out}/final_summary.json" ]] && [[ -f "${out}/final_samples.json" ]]; then
    echo "SKIP complete ${arm_id}" | tee -a "${log}"
    return
  fi

  local step
  step="$(checkpoint_step "${out}/checkpoint.pt")"
  if (( step < 40 )); then
    echo "PHASE1 ${arm_id} feature=${feature_mode} rank=${rank}" | tee -a "${log}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
      -m router.research.real_kv_transfer.residual_rollout \
      --config "${CONFIG}" \
      --mapper "${MAPPER}" \
      --output-dir "${out}" \
      --base-mode ridge \
      --feature-mode "${feature_mode}" \
      --residual-kind linear \
      --rank "${rank}" \
      --lr 3e-4 \
      --train-samples 32 \
      --val-samples 4 \
      --final-samples 0 \
      --steps 40 \
      --rollout-steps 32 \
      --max-seq-len 256 \
      --eval-every 10 \
      --save-every 10 \
      2>&1 | tee -a "${log}"
  fi

  echo "PHASE2 ${arm_id} feature=${feature_mode} rank=${rank}" | tee -a "${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" \
    -m router.research.real_kv_transfer.residual_rollout \
    --config "${CONFIG}" \
    --mapper "${MAPPER}" \
    --output-dir "${out}" \
    --base-mode ridge \
    --feature-mode "${feature_mode}" \
    --residual-kind linear \
    --rank "${rank}" \
    --lr 1e-4 \
    --train-samples 32 \
    --val-samples 4 \
    --final-samples 40 \
    --final-chunk-offset 56 \
    --steps 80 \
    --rollout-steps 32 \
    --max-seq-len 256 \
    --eval-every 10 \
    --save-every 10 \
    2>&1 | tee -a "${log}"
}

run_wave() {
  local arm_a="$1" feature_a="$2" rank_a="$3"
  local arm_b="$4" feature_b="$5" rank_b="$6"
  if [[ "${GPU_A}" == "${GPU_B}" ]]; then
    run_arm "${GPU_A}" "${arm_a}" "${feature_a}" "${rank_a}"
    run_arm "${GPU_B}" "${arm_b}" "${feature_b}" "${rank_b}"
    return
  fi
  run_arm "${GPU_A}" "${arm_a}" "${feature_a}" "${rank_a}" &
  local first=$!
  run_arm "${GPU_B}" "${arm_b}" "${feature_b}" "${rank_b}" &
  local second=$!
  local first_status second_status
  set +e
  wait "${first}"
  first_status=$?
  wait "${second}"
  second_status=$?
  set -e
  if (( first_status != 0 || second_status != 0 )); then
    echo "Wave failed: ${arm_a}=${first_status}, ${arm_b}=${second_status}" >&2
    return 1
  fi
}

run_wave ridge-r8 base 8 source-r8 source 8
run_wave source-minus-ridge-r8 source_minus_base 8 source-ridge-r8 source_base 8
run_wave source-ridge-r5-param-control source_base 5 oracle-residual-r8 oracle_residual 8

"${PYTHON_BIN}" "${REPO_ROOT}/research/kv-transfer/analyze_residual_feature_ablation.py" \
  "${OUTPUT_ROOT}" | tee "${OUTPUT_ROOT}/analysis-console.log"
find "${OUTPUT_ROOT}" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUTPUT_ROOT}/SHA256SUMS"
