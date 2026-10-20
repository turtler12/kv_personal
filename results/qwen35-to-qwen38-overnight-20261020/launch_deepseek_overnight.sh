#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/qwen35_campaign
REPO="$ROOT/repo"
PY="$ROOT/venv/bin/python"
ART="$ROOT/artifacts/s2-nu8-attn-r8-40.safetensors"
CACHE="$ROOT/cache"
RUNS="$ROOT/runs"
LOGS="$ROOT/work/overnight-full"
mkdir -p "$LOGS" "$RUNS"

launch() {
  local gpu="$1" name="$2" bench="$3" window="$4" examples="$5" seed="${6:-}"
  local cache="$CACHE/$name"
  local runs="$RUNS/$name"
  mkdir -p "$cache" "$runs"
  if [[ -n "$seed" && -d "$CACHE/$seed" ]]; then
    cp -a "$CACHE/$seed/." "$cache/"
  fi
  nohup env \
    CUDA_VISIBLE_DEVICES="$gpu" \
    KVT_CACHE_ROOT="$cache" KVT_RUN_ROOT="$runs" \
    "$PY" -m kvt --device cuda --dtype bfloat16 --json evaluate-benchmark \
      --prefill qwen35-9B --decode qwen38-27B \
      --benchmarks "$bench" --examples "$examples" \
      --transfer-split ctx --option-format letters \
      --native-window "$window" --mapper-file "$ART" \
      >"$LOGS/$name.log" 2>&1 &
  echo "$name gpu=$gpu pid=$! benchmark=$bench window=$window examples=$examples"
}

cd "$REPO"
launch 0 full-attn-quality-win2048 quality 2048 500 eval-s2-attn-win2048
launch 1 full-attn-contract-win2048 contractnli 2048 500 eval-s2-attn-win2048
launch 2 full-attn-bamboo-win2048 bamboo_paperqa_16k 2048 500
launch 3 full-attn-longhealth-win2048 longhealth_test 2048 500
launch 4 full-attn-longbench2-win2048 longbench2_28k 2048 500
launch 5 full-attn-quality-m0 quality 0 500 eval-s2-attn-m0
launch 6 full-attn-contract-m0 contractnli 0 500 eval-s2-attn-m0
launch 7 full-attn-quality-win1024 quality 1024 500 eval-s2-attn-win
