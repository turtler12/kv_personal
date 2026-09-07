#!/usr/bin/env bash
set -euo pipefail

CUTOFF="${1:-41}"
MODE="${2:-v4_moe_only}"
TP="${3:-8}"
DP="${4:-1}"
IMAGE="${FULLKV_IMAGE:-vllm-fullkv-hook:20260906-v2}"
BASE="${FULLKV_BASE_SERVICE:-deepseek-v4.service}"
EXP="${FULLKV_EXPERIMENT_SERVICE:-deepseek-v4-fullkv.service}"
HOOK_DIR="${FULLKV_HOOK_DIR:-/home/ubuntu/deepseek_fullkv_patch}"

sudo systemctl stop "$BASE"
sudo systemctl stop "$EXP" 2>/dev/null || true
sudo systemctl reset-failed "$EXP" 2>/dev/null || true
sudo docker rm -f deepseek-v4 2>/dev/null || true
for _ in $(seq 1 120); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -1)
  [ "$used" -lt 2000 ] && break
  sleep 2
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -1)
if [ "$used" -ge 2000 ]; then
  echo "HBM_RELEASE_FAILED $used" >&2
  sudo systemctl start "$BASE"
  exit 4
fi

rollback() {
  sudo systemctl stop "$EXP" 2>/dev/null || true
  sudo docker rm -f deepseek-v4 2>/dev/null || true
  sudo systemctl start "$BASE"
}
trap rollback ERR

sudo systemd-run --unit=deepseek-v4-fullkv --property=Type=simple \
  --property=TimeoutStartSec=0 --property=TimeoutStopSec=180 --property=Restart=no \
  /usr/bin/docker run --name deepseek-v4 --rm --gpus all --ipc=host \
  --shm-size=64g --network=host \
  -v /var/lib/deepseek/huggingface:/root/.cache/huggingface \
  -v /var/lib/deepseek/vllm-cache:/root/.cache/vllm \
  -v "$HOOK_DIR:/fullkv:ro" \
  -e PYTHONPATH=/fullkv -e FULLKV_SOURCE_OVERRIDE=1 -e FULLKV_MODE="$MODE" \
  -e FULLKV_MOE_CUTOFF="$CUTOFF" -e FULLKV_MIN_PREFILL_TOKENS=16 \
  --entrypoint vllm "$IMAGE" serve deepseek-ai/DeepSeek-V4-Flash-0731 \
  --host 127.0.0.1 --port 8000 --served-model-name deepseek-v4-flash-0731 \
  --trust-remote-code --kv-cache-dtype fp8 --block-size 256 \
  --enable-expert-parallel --tensor-parallel-size "$TP" --data-parallel-size "$DP" \
  --moe-backend auto --attention_config.use_fp4_indexer_cache False \
  --tokenizer-mode deepseek_v4 --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}' \
  --max-model-len 131072 --gpu-memory-utilization 0.81 \
  --max-num-batched-tokens 16384 --enforce-eager

for attempt in $(seq 1 100); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null; then
    trap - ERR
    echo "FULLKV_READY mode=$MODE cutoff=$CUTOFF attempt=$attempt"
    exit 0
  fi
  sudo systemctl is-active --quiet "$EXP" || exit 5
  sleep 5
done
exit 6
