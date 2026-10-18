#!/usr/bin/env bash
set -euo pipefail

# Start the validated Qwen3 1.7B -> 8B mapped-prefill service on one H200.
# The canonical mapper lives on the shared RunPod volume. Copy it to local SSD
# before loading because long-lived mmap/read traffic against geesefs is unsafe.

REPO_ROOT=${KVT_REPO_ROOT:-/opt/kv_cache}
PYTHON=${KVT_PYTHON:-/opt/kvt-runtime/bin/python}
MAPPER_SOURCE=${KVT_MAPPER_SOURCE:-/workspace/lambda_OT/kvt/v2_sup1k/mappers/G2n8sup1k.safetensors}
ARTIFACT_DIR=${KVT_ARTIFACT_DIR:-/opt/kvt-artifacts}
MAPPER_LOCAL=${KVT_MAPPER_LOCAL:-$ARTIFACT_DIR/G2n8sup1k.safetensors}
BIND=${KVT_BIND:-127.0.0.1}
PORT=${KVT_PORT:-8000}
MAX_CONTEXT_TOKENS=${KVT_MAX_CONTEXT_TOKENS:-32768}
MAX_NEW_TOKENS=${KVT_MAX_NEW_TOKENS:-1024}

if [[ ! -x "$PYTHON" ]]; then
  echo "missing runtime Python: $PYTHON" >&2
  exit 2
fi
if [[ ! -f "$MAPPER_SOURCE" ]]; then
  echo "missing canonical mapper: $MAPPER_SOURCE" >&2
  echo "attach the shared RunPod network volume at /workspace or set KVT_MAPPER_SOURCE" >&2
  exit 2
fi
if [[ ! -d "$REPO_ROOT/kvt" ]]; then
  echo "missing kvt runtime under: $REPO_ROOT" >&2
  exit 2
fi

mkdir -p "$ARTIFACT_DIR"
temporary="$MAPPER_LOCAL.partial.$$"
trap 'rm -f "$temporary"' EXIT
cp "$MAPPER_SOURCE" "$temporary"
mv -f "$temporary" "$MAPPER_LOCAL"
trap - EXIT

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE=${HF_HUB_CACHE:-/dev/shm/hf-hub}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export KVT_MAP_FUSED=1

mapper_digest=$(
  "$PYTHON" - "$MAPPER_LOCAL" <<'PY'
import sys
from pathlib import Path
from kvt.mapper import load_mapper_artifact

artifact = load_mapper_artifact(Path(sys.argv[1]), device="cpu")
print(artifact.digest())
PY
)

exec "$PYTHON" -m kvt \
  --device cuda:0 \
  --dtype bfloat16 \
  serve \
  --mapper "$MAPPER_LOCAL" \
  --mapper-digest "$mapper_digest" \
  --bind "$BIND" \
  --port "$PORT" \
  --max-context-tokens "$MAX_CONTEXT_TOKENS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --local-files-only
