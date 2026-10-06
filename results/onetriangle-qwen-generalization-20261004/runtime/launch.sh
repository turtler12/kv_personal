#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/onetriangle-qwen-generalization-20261004
PYTHON=/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python

cd "$ROOT"
exec "$PYTHON" demos/onetriangle-transfer/gpu_job.py \
  --run-dir runtime/server-run \
  --gpus 4,5,6 \
  -- env \
  ONETRIANGLE_LOCAL_FILES_ONLY=true \
  ONETRIANGLE_MAX_CONTEXT_TOKENS=16384 \
  ONETRIANGLE_MAX_SESSIONS=8 \
  ONETRIANGLE_MAX_CACHE_BYTES=17179869184 \
  'ONETRIANGLE_MAPPER_PATHS={"qwen3-8b->qwen3-32b":"/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt"}' \
  "$PYTHON" demos/onetriangle-transfer/server.py \
  --engine \
  --port 8776 \
  --results "$ROOT/results"
