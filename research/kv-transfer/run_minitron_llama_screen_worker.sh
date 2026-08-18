#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
CONFIG="${MINITRON_LLAMA_CONFIG:-${REPO_ROOT}/configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml}"
PROTOCOL="${MINITRON_LLAMA_PROTOCOL:-${REPO_ROOT}/configs/kv-transfer/minitron-4b-to-llama-8b-four-way-sweep-protocol.json}"
MAPPER_ROOT="${MINITRON_LLAMA_MAPPER_ROOT:-/home/ubuntu/kv-transfer-assets/minitron-to-llama/ridge}"
OUTPUT_ROOT="${1:?usage: run_minitron_llama_screen_worker.sh OUTPUT_ROOT GPU ARM_ID...}"
GPU="${2:?usage: run_minitron_llama_screen_worker.sh OUTPUT_ROOT GPU ARM_ID...}"
shift 2
(( $# > 0 )) || { echo "at least one ARM_ID is required" >&2; exit 2; }

for path in "${PY}" "${CONFIG}" "${PROTOCOL}"; do
  [[ -e "${path}" ]] || { echo "missing required input: ${path}" >&2; exit 2; }
done
export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/ubuntu/kv-transfer-local/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false

# Columns: base_mode k feature_mode residual_kind rank lr kv_mse_warmup.
describe_arm() {
  case "$1" in
    s01) echo "direct 1 base linear 8 1e-4 20" ;;
    s02) echo "direct 1 base linear 8 3e-4 20" ;;
    s03) echo "direct 1 base linear 8 1e-3 20" ;;
    s04) echo "direct 1 base linear 16 3e-4 20" ;;
    s05) echo "direct 1 base quadratic 8 3e-4 20" ;;
    s06) echo "ridge 1 base linear 4 3e-4 20" ;;
    s07) echo "ridge 1 base linear 8 1e-4 20" ;;
    s08) echo "ridge 1 base linear 8 3e-4 20" ;;
    s09) echo "ridge 1 base linear 8 1e-3 20" ;;
    s10) echo "ridge 1 base linear 16 3e-4 20" ;;
    s11) echo "ridge 1 base linear 32 3e-4 20" ;;
    s12) echo "ridge 1 base quadratic 8 3e-4 20" ;;
    s13) echo "ridge 1 source linear 8 3e-4 20" ;;
    s14) echo "ridge 1 source_minus_base linear 8 3e-4 20" ;;
    s15) echo "ridge 1 source_base linear 8 3e-4 20" ;;
    s16) echo "ridge 1 base linear 8 3e-4 0" ;;
    s17) echo "ridge 1 base quadratic 16 3e-4 20" ;;
    s18) echo "ridge 2 base linear 8 3e-4 20" ;;
    s19) echo "ridge 2 source_base linear 8 3e-4 20" ;;
    s20) echo "ridge 4 base linear 8 3e-4 20" ;;
    *) echo "unknown screen arm: $1" >&2; return 2 ;;
  esac
}

min_lr_for() {
  case "$1" in
    1e-4) echo "1e-5" ;;
    3e-4) echo "3e-5" ;;
    1e-3) echo "1e-4" ;;
    *) echo "unsupported learning rate: $1" >&2; return 2 ;;
  esac
}

mapper_sha_for() {
  case "$1" in
    1) echo "52a3880f12ea5907493820fa95cfc9cc766d2afa2877cb8069ffa93bcd586c50" ;;
    2) echo "046d76ebf43f51a55d8b2cb3caa241b73b82b26ee7db1e471fb4fca0c862702f" ;;
    4) echo "af8cfacd7ee8b6441244998a64fc878ad8bb368fa39f6f18eca131240cad82c9" ;;
    *) echo "unsupported mapper k: $1" >&2; return 2 ;;
  esac
}

wait_for_mapper() {
  local k="$1" path expected actual
  path="${MAPPER_ROOT}/mapper-k${k}.safetensors"
  expected="$(mapper_sha_for "${k}")"
  while true; do
    if [[ -f "${path}" ]]; then
      actual="$(sha256sum "${path}" | cut -d' ' -f1)"
      if [[ "${actual}" == "${expected}" ]]; then
        return
      fi
    fi
    echo "WAIT mapper k=${k} expected_sha256=${expected}" | tee -a "${worker_log}"
    sleep 20
  done
}

mkdir -p "${OUTPUT_ROOT}/screen" "${OUTPUT_ROOT}/workers" "${OUTPUT_ROOT}/repro"
worker_id="$(hostname)-gpu${GPU}"
worker_log="${OUTPUT_ROOT}/workers/${worker_id}.log"
worker_status="${OUTPUT_ROOT}/workers/${worker_id}.json"
worker_repro="${OUTPUT_ROOT}/repro/${worker_id}"
mkdir -p "${worker_repro}"
cp -f "${PROTOCOL}" "${worker_repro}/protocol.json"
cp -f "${CONFIG}" "${worker_repro}/config.yaml"
cp -f "${REPO_ROOT}/research/kv-transfer/run_minitron_llama_screen_worker.sh" \
  "${worker_repro}/run_minitron_llama_screen_worker.sh"
printf '%s\n' "${MINITRON_LLAMA_CODE_COMMIT:-exported-source-no-git-metadata}" \
  >"${worker_repro}/code-commit.txt"

failures=0
for arm_id in "$@"; do
  read -r base_mode k feature_mode residual_kind rank lr kv_warmup \
    < <(describe_arm "${arm_id}")
  wait_for_mapper "${k}"
  min_lr="$(min_lr_for "${lr}")"
  out="${OUTPUT_ROOT}/screen/${arm_id}"
  log="${out}/console.log"
  mkdir -p "${out}"
  if [[ -f "${out}/selection_summary.json" ]] && \
     "${PY}" - "${out}/progress.json" <<'PY' >/dev/null 2>&1
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
raise SystemExit(0 if path.is_file() and json.loads(path.read_text()).get("status") == "complete" else 1)
PY
  then
    echo "SKIP complete arm=${arm_id}" | tee -a "${worker_log}"
    continue
  fi

  "${PY}" - "${out}/arm.json" "${arm_id}" "${base_mode}" "${k}" \
    "${feature_mode}" "${residual_kind}" "${rank}" "${lr}" "${kv_warmup}" \
    "${GPU}" <<'PY'
import json, pathlib, socket, sys
path = pathlib.Path(sys.argv[1])
payload = {
    "arm_id": sys.argv[2], "base_mode": sys.argv[3], "ridge_k": int(sys.argv[4]),
    "feature_mode": sys.argv[5], "residual_kind": sys.argv[6], "rank": int(sys.argv[7]),
    "learning_rate": float(sys.argv[8]), "kv_mse_warmup_steps": int(sys.argv[9]),
    "gpu": int(sys.argv[10]), "host": socket.gethostname(), "phase": "screen",
}
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

  echo "START arm=${arm_id} base=${base_mode} k=${k} feature=${feature_mode} kind=${residual_kind} rank=${rank} lr=${lr} kv_warmup=${kv_warmup}" \
    | tee -a "${worker_log}" "${log}"
  started="$(date -u +%FT%TZ)"
  set +e
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" \
    -m router.research.real_kv_transfer.residual_rollout \
    --config "${CONFIG}" \
    --mapper "${MAPPER_ROOT}/mapper-k${k}.safetensors" \
    --output-dir "${out}" \
    --base-mode "${base_mode}" \
    --feature-mode "${feature_mode}" \
    --residual-kind "${residual_kind}" \
    --rank "${rank}" \
    --sample-offset 128 \
    --train-samples 32 \
    --val-samples 8 \
    --final-samples 0 \
    --steps 80 \
    --kv-warmup-steps "${kv_warmup}" \
    --rollout-steps 32 \
    --max-seq-len 256 \
    --lr "${lr}" \
    --lr-schedule cosine \
    --min-lr "${min_lr}" \
    --warmup-steps 5 \
    --weight-decay 1e-5 \
    --eval-every 20 \
    --save-every 20 \
    --seed 20260818 \
    2>&1 | tee -a "${log}"
  status=${PIPESTATUS[0]}
  set -e
  finished="$(date -u +%FT%TZ)"
  "${PY}" - "${out}/worker-result.json" "${status}" "${started}" "${finished}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps({"exit_status": int(sys.argv[2]), "started_at_utc": sys.argv[3], "finished_at_utc": sys.argv[4]}, indent=2, sort_keys=True) + "\n")
PY
  if (( status != 0 )); then
    failures=$((failures + 1))
    touch "${out}/FAILED"
    echo "FAILED arm=${arm_id} status=${status}" | tee -a "${worker_log}"
  else
    rm -f "${out}/FAILED"
    touch "${out}/COMPLETE"
    echo "COMPLETE arm=${arm_id}" | tee -a "${worker_log}"
  fi
done

"${PY}" - "${worker_status}" "${failures}" "$@" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps({"failures": int(sys.argv[2]), "arms": sys.argv[3:], "status": "complete" if int(sys.argv[2]) == 0 else "failed"}, indent=2, sort_keys=True) + "\n")
PY
(( failures == 0 ))
