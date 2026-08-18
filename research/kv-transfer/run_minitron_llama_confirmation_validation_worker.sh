#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
CONFIG="${MINITRON_LLAMA_CONFIG:-${REPO_ROOT}/configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml}"
MAPPER_ROOT="${MINITRON_LLAMA_MAPPER_ROOT:-/home/ubuntu/kv-transfer-assets/minitron-to-llama/ridge}"
OUTPUT_ROOT="${1:?usage: run_minitron_llama_confirmation_validation_worker.sh OUTPUT_ROOT GPU RUN:STEP...}"
GPU="${2:?usage: run_minitron_llama_confirmation_validation_worker.sh OUTPUT_ROOT GPU RUN:STEP...}"
shift 2
(( $# > 0 )) || { echo "at least one RUN:STEP is required" >&2; exit 2; }

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/ubuntu/kv-transfer-local/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUTPUT_ROOT}/confirmation-validation" "${OUTPUT_ROOT}/workers"
worker_id="confirmation-validation-$(hostname)-gpu${GPU}"
worker_log="${OUTPUT_ROOT}/workers/${worker_id}.log"
failures=0
for spec in "$@"; do
  run_id="${spec%%:*}"
  step="${spec##*:}"
  run_dir="${OUTPUT_ROOT}/confirmation/${run_id}"
  arm_json="${run_dir}/arm.json"
  checkpoint="${run_dir}/checkpoint-step-$(printf '%05d' "${step}").pt"
  [[ -f "${arm_json}" && -f "${checkpoint}" ]] || {
    echo "missing confirmation input for ${spec}" >&2; exit 2;
  }
  read -r base_mode k feature_mode residual_kind rank lr seed < <(
    "${PY}" - "${arm_json}" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding="utf-8"))
print(row["base_mode"], row["ridge_k"], row["feature_mode"], row["residual_kind"], row["rank"], row["learning_rate"], row["seed"])
PY
  )
  out="${OUTPUT_ROOT}/confirmation-validation/${run_id}-step-${step}"
  log="${out}/console.log"
  mkdir -p "${out}"
  if [[ -f "${out}/validation_scale_sweep.json" ]]; then
    echo "SKIP ${spec}" | tee -a "${worker_log}"
    continue
  fi
  echo "VALIDATE ${spec}" | tee -a "${worker_log}" "${log}"
  started="$(date -u +%FT%TZ)"
  set +e
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" \
    -m router.research.real_kv_transfer.residual_rollout \
    --config "${CONFIG}" --mapper "${MAPPER_ROOT}/mapper-k${k}.safetensors" \
    --output-dir "${out}" --base-mode "${base_mode}" --feature-mode "${feature_mode}" \
    --residual-kind "${residual_kind}" --rank "${rank}" \
    --sample-offset 256 --train-samples 64 --val-samples 16 --final-samples 0 \
    --steps "${step}" --rollout-steps 32 --max-seq-len 256 --lr "${lr}" \
    --seed "${seed}" --eval-only --checkpoint "${checkpoint}" \
    --residual-scales 0.0 0.25 0.5 0.75 1.0 1.25 \
    2>&1 | tee -a "${log}"
  status=${PIPESTATUS[0]}
  set -e
  finished="$(date -u +%FT%TZ)"
  "${PY}" - "${out}/worker-result.json" "${status}" "${started}" "${finished}" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "exit_status": int(sys.argv[2]),
    "started_at_utc": sys.argv[3],
    "finished_at_utc": sys.argv[4],
}, indent=2, sort_keys=True) + "\n")
PY
  if (( status != 0 )); then
    failures=$((failures + 1)); touch "${out}/FAILED"
  else
    rm -f "${out}/FAILED"; touch "${out}/COMPLETE"
  fi
done
printf '{"failures":%d}\n' "${failures}" >"${OUTPUT_ROOT}/workers/${worker_id}.json"
(( failures == 0 ))
