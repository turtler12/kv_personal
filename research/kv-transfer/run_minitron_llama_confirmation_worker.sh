#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
CONFIG="${MINITRON_LLAMA_CONFIG:-${REPO_ROOT}/configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml}"
MAPPER_ROOT="${MINITRON_LLAMA_MAPPER_ROOT:-/home/ubuntu/kv-transfer-assets/minitron-to-llama/ridge}"
OUTPUT_ROOT="${1:?usage: run_minitron_llama_confirmation_worker.sh OUTPUT_ROOT GPU ARM_JSON SEED...}"
GPU="${2:?usage: run_minitron_llama_confirmation_worker.sh OUTPUT_ROOT GPU ARM_JSON SEED...}"
ARM_JSON="${3:?usage: run_minitron_llama_confirmation_worker.sh OUTPUT_ROOT GPU ARM_JSON SEED...}"
shift 3
(( $# > 0 )) || { echo "at least one SEED is required" >&2; exit 2; }
[[ -f "${ARM_JSON}" ]] || { echo "missing arm metadata: ${ARM_JSON}" >&2; exit 2; }

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/ubuntu/kv-transfer-local/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

read -r arm_id base_mode k feature_mode residual_kind rank lr kv_warmup < <(
  "${PY}" - "${ARM_JSON}" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding="utf-8"))
print(row["arm_id"], row["base_mode"], row["ridge_k"], row["feature_mode"], row["residual_kind"], row["rank"], row["learning_rate"], row["kv_mse_warmup_steps"])
PY
)
case "${lr}" in
  0.0001|1e-4) min_lr="1e-5" ;;
  0.0003|3e-4) min_lr="3e-5" ;;
  0.001|1e-3) min_lr="1e-4" ;;
  *) echo "unsupported learning rate: ${lr}" >&2; exit 2 ;;
esac
mapper="${MAPPER_ROOT}/mapper-k${k}.safetensors"
[[ -f "${mapper}" ]] || { echo "missing mapper: ${mapper}" >&2; exit 2; }

mkdir -p "${OUTPUT_ROOT}/confirmation" "${OUTPUT_ROOT}/workers"
worker_id="confirmation-$(hostname)-gpu${GPU}-${arm_id}"
worker_log="${OUTPUT_ROOT}/workers/${worker_id}.log"
failures=0
for seed in "$@"; do
  run_id="${arm_id}-seed-${seed}"
  out="${OUTPUT_ROOT}/confirmation/${run_id}"
  log="${out}/console.log"
  mkdir -p "${out}"
  if [[ -f "${out}/selection_summary.json" ]]; then
    echo "SKIP confirmation run=${run_id}" | tee -a "${worker_log}"
    continue
  fi
  "${PY}" - "${out}/arm.json" "${ARM_JSON}" "${seed}" <<'PY'
import json, pathlib, socket, sys
row = json.load(open(sys.argv[2], encoding="utf-8"))
row.update({"phase": "confirmation", "seed": int(sys.argv[3]), "host": socket.gethostname()})
pathlib.Path(sys.argv[1]).write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
PY
  echo "CONFIRM run=${run_id}" | tee -a "${worker_log}" "${log}"
  started="$(date -u +%FT%TZ)"
  set +e
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" \
    -m router.research.real_kv_transfer.residual_rollout \
    --config "${CONFIG}" --mapper "${mapper}" --output-dir "${out}" \
    --base-mode "${base_mode}" --feature-mode "${feature_mode}" \
    --residual-kind "${residual_kind}" --rank "${rank}" \
    --sample-offset 256 --train-samples 64 --val-samples 16 --final-samples 0 \
    --steps 120 --kv-warmup-steps "${kv_warmup}" --rollout-steps 32 \
    --max-seq-len 256 --lr "${lr}" --lr-schedule cosine --min-lr "${min_lr}" \
    --warmup-steps 5 --weight-decay 1e-5 --eval-every 20 --save-every 20 \
    --seed "${seed}" 2>&1 | tee -a "${log}"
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
