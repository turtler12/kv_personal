#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
OUTPUT_ROOT="${1:?usage: run_llama31_minitron_campaign.sh OUTPUT_ROOT [STAGE_ROOT]}"
STAGE_ROOT="${2:-/home/ubuntu/kv-runs/llama31-minitron-stage-20260817T235300Z}"
PROTOCOL="${REPO_ROOT}/configs/kv-transfer/llama31-minitron-bidirectional-protocol.json"
PROTOCOL_AMENDMENT="${REPO_ROOT}/configs/kv-transfer/llama31-minitron-bidirectional-protocol-amendment-001.json"
PRIMARY_CONFIG="${REPO_ROOT}/configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml"
REVERSE_CONFIG="${REPO_ROOT}/configs/kv-transfer/llama31-8b-to-minitron-4b-width.yaml"

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/ubuntu/kv-transfer-local/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/home/ubuntu/kv-transfer/huggingface/datasets}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

for path in "${PY}" "${PROTOCOL}" "${PROTOCOL_AMENDMENT}" "${PRIMARY_CONFIG}" "${REVERSE_CONFIG}"; do
  [[ -e "${path}" ]] || { echo "missing required input: ${path}" >&2; exit 2; }
done

mkdir -p "${OUTPUT_ROOT}/repro"
sha256sum \
  "${PROTOCOL}" "${PROTOCOL_AMENDMENT}" "${PRIMARY_CONFIG}" "${REVERSE_CONFIG}" \
  "${REPO_ROOT}/research/router/research/real_kv_transfer/pipeline.py" \
  "${REPO_ROOT}/research/router/research/real_kv_transfer/modeling.py" \
  "${REPO_ROOT}/research/router/research/real_kv_transfer/residual_rollout.py" \
  "${REPO_ROOT}/research/kv-transfer/run_llama31_minitron_campaign.sh" \
  >"${OUTPUT_ROOT}/repro/frozen-inputs.sha256"
cp "${PROTOCOL}" "${OUTPUT_ROOT}/repro/protocol.json"
cp "${PROTOCOL_AMENDMENT}" "${OUTPUT_ROOT}/repro/protocol-amendment-001.json"
cp "${PRIMARY_CONFIG}" "${OUTPUT_ROOT}/repro/primary-config.yaml"
cp "${REVERSE_CONFIG}" "${OUTPUT_ROOT}/repro/reverse-config.yaml"
cp "${REPO_ROOT}/research/kv-transfer/run_llama31_minitron_campaign.sh" \
  "${OUTPUT_ROOT}/repro/run_campaign.sh"
printf '%s\n' "${LLAMA_MINITRON_CODE_COMMIT:-exported-source-no-git-metadata}" \
  >"${OUTPUT_ROOT}/repro/code-commit.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader \
  >"${OUTPUT_ROOT}/repro/gpu-inventory.csv"

wait_for_models() {
  while [[ ! -f "${STAGE_ROOT}/COMPLETE" ]]; do
    if [[ -f "${STAGE_ROOT}/FAILED" ]]; then
      echo "model staging failed; see ${STAGE_ROOT}/download.log" >&2
      return 1
    fi
    sleep 20
  done
}

stage_passed() {
  local run_dir="$1" stage="$2"
  "${PY}" - "$run_dir/stages/$stage.json" <<'PY' >/dev/null 2>&1
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
raise SystemExit(0 if path.is_file() and json.loads(path.read_text()).get("passed") is True else 1)
PY
}

run_stage() {
  local gpu="$1" config="$2" run_dir="$3" stage="$4" log="$5"
  if stage_passed "$run_dir" "$stage"; then
    echo "SKIP passed stage=${stage}" | tee -a "$log"
    return
  fi
  echo "RUN stage=${stage}" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$gpu" "${PY}" -m router.research.real_kv_transfer.cli \
    --config "$config" --run-dir "$run_dir" --json "$stage" 2>&1 | tee -a "$log"
}

train_rank() {
  local gpu="$1" config="$2" mapper="$3" direction_dir="$4" rank="$5" log="$6"
  local out="${direction_dir}/residual/rank-${rank}"
  mkdir -p "$out"
  if [[ -f "$out/checkpoint-step-00080.pt" ]]; then
    echo "SKIP trained rank=${rank}" | tee -a "$log"
    return
  fi
  echo "TRAIN rank=${rank}" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$gpu" "${PY}" -m router.research.real_kv_transfer.residual_rollout \
    --config "$config" --mapper "$mapper" --output-dir "$out" \
    --base-mode ridge --feature-mode base --residual-kind linear --rank "$rank" \
    --train-samples 32 --val-samples 8 --final-samples 0 \
    --steps 80 --kv-warmup-steps 20 --rollout-steps 32 --max-seq-len 256 \
    --lr 3e-4 --lr-schedule cosine --min-lr 3e-5 --warmup-steps 5 \
    --eval-every 20 --save-every 20 2>&1 | tee -a "$log"
}

evaluate_grid() {
  local gpu="$1" config="$2" mapper="$3" direction_dir="$4" rank="$5" log="$6"
  local step checkpoint out
  for step in 20 40 60 80; do
    checkpoint="${direction_dir}/residual/rank-${rank}/checkpoint-step-$(printf '%05d' "$step").pt"
    out="${direction_dir}/validation/rank-${rank}-step-${step}"
    if [[ -f "$out/selection_summary.json" ]]; then
      echo "SKIP validation rank=${rank} step=${step}" | tee -a "$log"
      continue
    fi
    mkdir -p "$out"
    echo "VALIDATE rank=${rank} step=${step}" | tee -a "$log"
    CUDA_VISIBLE_DEVICES="$gpu" "${PY}" -m router.research.real_kv_transfer.residual_rollout \
      --config "$config" --mapper "$mapper" --output-dir "$out" \
      --base-mode ridge --feature-mode base --residual-kind linear --rank "$rank" \
      --train-samples 32 --val-samples 8 --final-samples 0 \
      --steps "$step" --rollout-steps 32 --max-seq-len 256 --lr 3e-4 \
      --eval-only --checkpoint "$checkpoint" \
      --residual-scales 0.25 0.5 0.75 1.0 2>&1 | tee -a "$log"
  done
}

select_candidate() {
  local direction_dir="$1"
  "${PY}" - "$direction_dir" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows=[]
for path in root.glob("validation/rank-*-step-*/selection_summary.json"):
    row=json.loads(path.read_text())
    rows.append({
        "rank": int(row["rank"]),
        "step": int(row["step"]),
        "alpha": float(row["residual_scale"]),
        "validation_kl32": float(row["validation_kl32"]),
        "validation_kl32_se": float(row.get("validation_kl32_se", 0.0)),
        "validation_ridge_kl32": float(row["validation_ridge_kl32"]),
        "checkpoint": str(root / "residual" / f"rank-{row['rank']}" / f"checkpoint-step-{int(row['step']):05d}.pt"),
        "selection_summary": str(path),
    })
if len(rows) != 12:
    raise SystemExit(f"expected 12 validated rank/checkpoint candidates, found {len(rows)}")
rows.sort(key=lambda r:(r["validation_kl32"],r["rank"],r["step"],r["alpha"]))
payload={"schema_version":"llama31-minitron-residual-selection/v1","rule":"lowest validation KL32, then smaller rank, earlier step, smaller alpha","selected":rows[0],"candidates":rows}
(root / "selection.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
print(json.dumps(rows[0],sort_keys=True))
PY
}

run_final() {
  local gpu="$1" config="$2" mapper="$3" direction_dir="$4" log="$5"
  local selected rank step alpha checkpoint packaged out
  selected="$(select_candidate "$direction_dir")"
  read -r rank step alpha checkpoint < <("${PY}" -c 'import json,sys; x=json.loads(sys.argv[1]); print(x["rank"],x["step"],x["alpha"],x["checkpoint"])' "$selected")
  out="${direction_dir}/final"
  if [[ -f "$out/final_summary.json" && -f "$out/final_samples.json" ]]; then
    echo "SKIP final" | tee -a "$log"
    return
  fi
  mkdir -p "$out"
  packaged="$out/selected-checkpoint.pt"
  "${PY}" - "$checkpoint" "$packaged" "$alpha" <<'PY'
import pathlib
import sys

import torch

from router.research.real_kv_transfer.residual_rollout import checkpoint_with_residual_scale

checkpoint_with_residual_scale(
    pathlib.Path(sys.argv[1]),
    pathlib.Path(sys.argv[2]),
    scale=float(sys.argv[3]),
    torch=torch,
)
PY
  echo "FINAL rank=${rank} step=${step} alpha=${alpha}" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$gpu" "${PY}" -m router.research.real_kv_transfer.residual_rollout \
    --config "$config" --mapper "$mapper" --output-dir "$out" \
    --base-mode ridge --feature-mode base --residual-kind linear --rank "$rank" \
    --train-samples 32 --val-samples 8 --final-samples 28 --final-chunk-offset 256 \
    --steps "$step" --rollout-steps 32 --max-seq-len 256 --lr 3e-4 \
    --residual-scale "$alpha" --checkpoint "$packaged" 2>&1 | tee -a "$log"
}

run_direction() {
  local gpu="$1" id="$2" config="$3"
  local direction_dir="${OUTPUT_ROOT}/${id}"
  local static_dir="${direction_dir}/ridge"
  local log="${direction_dir}/campaign.log"
  mkdir -p "$direction_dir"
  trap 'touch "${direction_dir}/FAILED"' ERR

  for stage in doctor stage0 smoke controls capture fit; do
    run_stage "$gpu" "$config" "$static_dir" "$stage" "$log"
  done
  local mapper
  mapper="$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_path"])' "$static_dir/fit/selection.json")"
  [[ -f "$mapper" ]] || { echo "selected mapper missing: $mapper" >&2; return 1; }

  local rank
  for rank in 4 8 16; do
    train_rank "$gpu" "$config" "$mapper" "$direction_dir" "$rank" "$log"
    evaluate_grid "$gpu" "$config" "$mapper" "$direction_dir" "$rank" "$log"
  done
  run_final "$gpu" "$config" "$mapper" "$direction_dir" "$log"
  rm -f "${direction_dir}/FAILED"
  touch "${direction_dir}/COMPLETE"
}

wait_for_models
run_direction 0 minitron-4b-to-llama-8b "$PRIMARY_CONFIG" &
primary_pid=$!
run_direction 1 llama-8b-to-minitron-4b "$REVERSE_CONFIG" &
reverse_pid=$!
set +e
wait "$primary_pid"; primary_status=$?
wait "$reverse_pid"; reverse_status=$?
set -e
"${PY}" - "$OUTPUT_ROOT" "$primary_status" "$reverse_status" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
payload={"primary_exit_status":int(sys.argv[2]),"reverse_exit_status":int(sys.argv[3])}
payload["status"]="complete" if payload["primary_exit_status"]==payload["reverse_exit_status"]==0 else "failed"
(root / "campaign-status.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
PY
if (( primary_status != 0 || reverse_status != 0 )); then
  touch "${OUTPUT_ROOT}/FAILED"
  exit 1
fi
touch "${OUTPUT_ROOT}/COMPLETE"
