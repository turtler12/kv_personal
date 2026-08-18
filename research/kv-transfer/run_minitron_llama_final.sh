#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${KV_TRANSFER_PYTHON:-${REPO_ROOT}/research/kv-transfer/.venv/bin/python}"
CONFIG="${MINITRON_LLAMA_CONFIG:-${REPO_ROOT}/configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml}"
MAPPER_ROOT="${MINITRON_LLAMA_MAPPER_ROOT:-/home/ubuntu/kv-transfer-assets/minitron-to-llama/ridge}"
OUTPUT_ROOT="${1:?usage: run_minitron_llama_final.sh OUTPUT_ROOT GPU}"
GPU="${2:?usage: run_minitron_llama_final.sh OUTPUT_ROOT GPU}"
SELECTION="${OUTPUT_ROOT}/confirmation-selection.json"
PROTOCOL_AMENDMENT="${REPO_ROOT}/research/kv-transfer/frozen_protocol_amendment_20260818.json"
DATASET_PIN_AMENDMENT="${REPO_ROOT}/research/kv-transfer/frozen_protocol_amendment_002_wikitext_revision.json"
[[ -f "${SELECTION}" ]] || { echo "missing frozen selection: ${SELECTION}" >&2; exit 2; }
[[ -f "${PROTOCOL_AMENDMENT}" ]] || { echo "missing protocol amendment: ${PROTOCOL_AMENDMENT}" >&2; exit 2; }
[[ -f "${DATASET_PIN_AMENDMENT}" ]] || { echo "missing dataset-pin amendment: ${DATASET_PIN_AMENDMENT}" >&2; exit 2; }

export PYTHONPATH="${REPO_ROOT}/research:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/ubuntu/kv-transfer-local/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false

read -r arm_id base_mode k feature_mode residual_kind rank lr kv_warmup steps alpha < <(
  "${PY}" - "${SELECTION}" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding="utf-8"))["selected"]
print(row["arm_id"], row["base_mode"], row["ridge_k"], row["feature_mode"], row["residual_kind"], row["rank"], row["learning_rate"], row["kv_mse_warmup_steps"], row["selected_step"], row["residual_scale"])
PY
)
case "${lr}" in
  0.0001|1e-4) min_lr="1e-5" ;;
  0.0003|3e-4) min_lr="3e-5" ;;
  0.001|1e-3) min_lr="1e-4" ;;
  *) echo "unsupported learning rate: ${lr}" >&2; exit 2 ;;
esac
learned_mapper="${MAPPER_ROOT}/mapper-k${k}.safetensors"
ridge_mapper="${MAPPER_ROOT}/mapper-k1.safetensors"
final_root="${OUTPUT_ROOT}/final"
learned_out="${final_root}/learned"
ridge_out="${final_root}/ridge-comparator"
mkdir -p "${learned_out}" "${ridge_out}"
cp -f "${SELECTION}" "${final_root}/frozen-confirmation-selection.json"
cp -f "${PROTOCOL_AMENDMENT}" "${final_root}/frozen-protocol-amendment.json"
cp -f "${DATASET_PIN_AMENDMENT}" "${final_root}/frozen-protocol-amendment-002.json"
source_checkpoint="${OUTPUT_ROOT}/confirmation/${arm_id}-seed-20260818/checkpoint-step-$(printf '%05d' "${steps}").pt"
[[ -f "${source_checkpoint}" ]] || {
  echo "missing fixed-seed confirmation checkpoint: ${source_checkpoint}" >&2
  exit 2
}
packaged="${learned_out}/selected-checkpoint.pt"
"${PY}" - "${source_checkpoint}" "${packaged}" "${alpha}" <<'PY'
import pathlib, sys, torch
from router.research.real_kv_transfer.residual_rollout import checkpoint_with_residual_scale
checkpoint_with_residual_scale(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), scale=float(sys.argv[3]), torch=torch)
PY
if [[ ! -f "${learned_out}/final_summary.json" ]]; then
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" \
    -m router.research.real_kv_transfer.residual_rollout \
    --config "${CONFIG}" --mapper "${learned_mapper}" --output-dir "${learned_out}" \
    --base-mode "${base_mode}" --feature-mode "${feature_mode}" \
    --residual-kind "${residual_kind}" --rank "${rank}" \
    --sample-offset 256 --train-samples 64 --val-samples 16 \
    --final-samples 64 --final-chunk-offset 512 --steps "${steps}" \
    --rollout-steps 32 --max-seq-len 256 --lr "${lr}" \
    --residual-scale "${alpha}" --checkpoint "${packaged}" \
    2>&1 | tee "${learned_out}/console.log"
fi

if [[ "${k}" == "1" ]]; then
  # The learned final evaluator already measures direct, k=1 ridge, and the
  # selected residual on each exact held-out sample. Reuse those paired ridge
  # rows rather than paying for a duplicate held-out pass.
  cp -f "${learned_out}/final_summary.json" "${ridge_out}/final_summary.json"
  cp -f "${learned_out}/final_samples.json" "${ridge_out}/final_samples.json"
  "${PY}" - "${ridge_out}/paired-evaluation-reuse.json" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "ridge_k": 1,
    "source": "../learned/final_summary.json and ../learned/final_samples.json",
    "reason": "selected learned mapper is k=1, so the learned final pass already contains the exact paired k=1 ridge comparator",
}, indent=2, sort_keys=True) + "\n")
PY
else
  dummy="${ridge_out}/zero-residual-checkpoint.pt"
  "${PY}" - "${ridge_mapper}" "${dummy}" <<'PY'
import pathlib, sys, torch
from router.research.real_kv_transfer.mapper import load_mapper_artifact
from router.research.real_kv_transfer.residual_rollout import SameLayerLowRankKVResidual, mapper_provenance, save_checkpoint
mapper_path = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
artifact = load_mapper_artifact(mapper_path, device="cpu", dtype=torch.float32)
first = artifact.layer_maps[0]
residual = SameLayerLowRankKVResidual(torch=torch, layers=len(artifact.layer_maps), heads=first.kv_heads, head_dim=artifact.head_dim, rank=1, scale=0.0)
optimizer = torch.optim.AdamW(residual.parameters(), lr=1e-4)
save_checkpoint(out, torch=torch, residual=residual, optimizer=optimizer, step=1, base_mode="ridge", feature_mode="base", **mapper_provenance(mapper_path))
PY
  if [[ ! -f "${ridge_out}/final_summary.json" ]]; then
    CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" \
      -m router.research.real_kv_transfer.residual_rollout \
      --config "${CONFIG}" --mapper "${ridge_mapper}" --output-dir "${ridge_out}" \
      --base-mode ridge --feature-mode base --residual-kind linear --rank 1 \
      --sample-offset 256 --train-samples 64 --val-samples 16 \
      --final-samples 64 --final-chunk-offset 512 --steps 1 \
      --rollout-steps 32 --max-seq-len 256 --lr 1e-4 \
      --residual-scale 0.0 --checkpoint "${dummy}" \
      2>&1 | tee "${ridge_out}/console.log"
  fi
fi

touch "${final_root}/COMPLETE"
