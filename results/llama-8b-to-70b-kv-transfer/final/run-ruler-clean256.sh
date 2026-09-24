#!/usr/bin/env bash
set -euo pipefail

repo=/home/ubuntu/kv_cache_llama_8b_70b_20260923
python=/home/ubuntu/ultravox-live-venv/bin/python
run_root=/home/ubuntu/kv-runs/llama-8b-to-70b

cd "$repo"
PYTHONPATH=research "$python" -m \
  router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair \
  --cases "$repo/results/llama-8b-to-70b-kv-transfer/benchmarks/ruler-8192-full80.jsonl" \
  --mapper "$run_root/ridge-k2-s96x256-l1.safetensors" \
  --output "$run_root/sparse-exact-ruler-full80-b1536-halo8-clean256.json" \
  --block-size 64 \
  --selected-token-budget 1536 \
  --raw-head 128 \
  --raw-tail 128 \
  --attention-layer-count 4 \
  --selection-mode mean \
  --background-value-scale 1.0 \
  --cache-mode sparse_exact \
  --block-halo 8 \
  --max-new-tokens 256 \
  --target-max-memory '{"0":"12GiB","1":"60GiB","cpu":"300GiB"}' \
  --no-resume
