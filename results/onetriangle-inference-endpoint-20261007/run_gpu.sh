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
case "${1:-}" in
  benchmark)
    exec flock -n /home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock \
      "$PY" demos/onetriangle-transfer/gpu_job.py --gpus 0,1,2 --run-dir "$OUT/benchmark-${2:-v1}" -- \
      "$PY" demos/onetriangle-transfer/benchmark_chat.py \
      --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
      --output "$OUT/benchmark-${2:-v1}.json" --documents 4 --max-tokens 32 --lengths 4096 8192 16000 --repetitions 3
    ;;
  serve)
    exec flock -n /home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock \
      "$PY" demos/onetriangle-transfer/gpu_job.py --gpus 0,1,2 --run-dir "$OUT/server-${2:-v1}" -- \
      "$PY" demos/onetriangle-transfer/server.py --engine --chat --port 8780 --results "$OUT/http-events"
    ;;
  legacy)
    "$PY" demos/onetriangle-transfer/benchmark.py \
      --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
      --output "$OUT/legacy-${2:-v1}" --base-url http://127.0.0.1:8780 \
      --documents 128 --latency-documents 4 --repetitions 3 --lengths 512 2048 8192
    exec "$PY" demos/onetriangle-transfer/verify_results.py "$OUT/legacy-${2:-v1}" \
      --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
      --frozen-manifest results/onetriangle-qwen-studio-20261003/frozen-evaluation-v4.json \
      --checkpoint /home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt
    ;;
  *) echo "usage: bash run_gpu.sh benchmark|serve|legacy UNIQUE_RUN_NAME" >&2; exit 2 ;;
esac
