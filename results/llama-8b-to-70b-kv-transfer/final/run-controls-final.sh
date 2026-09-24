#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/kv_cache_llama_8b_70b_20260923

exec env \
  PYTHONPATH=research \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/ubuntu/ultravox-live-venv/bin/python -u -m \
  router.research.real_kv_transfer.llama_8b_to_70b_saliency_controls \
  --cases results/llama-8b-to-70b-kv-transfer/benchmarks/ruler-8192-full80.jsonl \
  --output /home/ubuntu/kv-runs/llama-8b-to-70b/sparse-exact-controls-ruler80-v4.json \
  --margin 0.05 \
  --source-max-memory '{"0":"24GiB","cpu":"300GiB"}' \
  --block-size 64 \
  --selected-token-budget 1536 \
  --raw-head 128 \
  --raw-tail 128 \
  --attention-layer-count 4 \
  --selection-mode mean \
  --cache-mode sparse_exact \
  --block-halo 8 \
  --background-value-scale 1.0 \
  --shuffle-seed 20260923 \
  --max-new-tokens 128 \
  --target-max-memory '{"0":"6GiB","1":"61GiB","cpu":"300GiB"}'
