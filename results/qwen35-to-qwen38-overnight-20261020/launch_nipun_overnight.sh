#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ubuntu/qwen35_campaign
REPO="$ROOT/repo"
PY="$ROOT/venv/bin/python"
ATTN="$ROOT/artifacts/s2-nu8-attn-r8-40.safetensors"
ALL="$ROOT/artifacts/s2-nu8-all-r16-40.safetensors"
LOGS="$ROOT/work/overnight-full"
mkdir -p "$LOGS" "$ROOT/cache" "$ROOT/runs"
launch() {
  local gpu="$1" name="$2" bench="$3" window="$4" artifact="$5"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" \
    KVT_CACHE_ROOT="$ROOT/cache/$name" KVT_RUN_ROOT="$ROOT/runs/$name" \
    "$PY" -m kvt --device cuda --dtype bfloat16 --json evaluate-benchmark \
      --prefill qwen35-9B --decode qwen38-27B --benchmarks $bench --examples 500 \
      --transfer-split ctx --option-format letters --native-window "$window" \
      --mapper-file "$artifact" >"$LOGS/$name.log" 2>&1 &
  echo "$name gpu=$gpu pid=$!"
}
cd "$REPO"
launch 0 full-attn-longbench2-m0 longbench2_28k 0 "$ATTN"
launch 1 full-attn-short-m0 "hellaswag piqa arc_challenge" 0 "$ATTN"
launch 2 full-allstate-quality-contract-m0 "quality contractnli" 0 "$ALL"
launch 3 full-allstate-quality-contract-win2048 "quality contractnli" 2048 "$ALL"
