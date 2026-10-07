#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/onetriangle-inference-endpoint-20261007
export HF_HOME=/dev/shm/onetriangle-qwen-cache
export ONETRIANGLE_MAPPER_PATHS='{"qwen3-8b->qwen3-32b":"/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt"}'
export ONETRIANGLE_CHAT_MAPPER_SHA256=f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c
export ONETRIANGLE_MAX_CONTEXT_TOKENS=16384
export ONETRIANGLE_MAX_CACHE_BYTES=17179869184
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python
OUT=/home/ubuntu/onetriangle-inference-endpoint-20261007/runs
mkdir -p "$OUT"
exec flock -n /home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock \
  "$PY" demos/onetriangle-transfer/gpu_job.py --gpus 0,1,2 --run-dir "$OUT/boundary-probe-v2" -- \
  "$PY" results/onetriangle-inference-endpoint-20261007/probe_boundaries.py
