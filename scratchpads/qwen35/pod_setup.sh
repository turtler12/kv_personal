#!/bin/bash
# Qwen3.5 mapper pod (branch qwen35-mapper): venv from the /workspace env artifact (read-only) into /root/kvc/.venv,
# flash-linear-attention for the fast Gated DeltaNet kernels (branch-only, not in uv.lock), pinned Qwen3.5 weights in /dev/shm.
set -uo pipefail
say() { echo "$(date -u +%FT%TZ) $*"; }
cd /root/kvc || exit 1
export KVT_DURABLE=/workspace/kvt
bash scripts/venv/restore_env.sh /root/kvc /root/kvc/.venv
UV_PROJECT_ENVIRONMENT=/root/kvc/.venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy uv sync --locked --extra scorers || { say "uv sync failed"; exit 1; }
UV_CACHE_DIR=/root/uv-cache uv pip install --python /root/kvc/.venv/bin/python "flash-linear-attention==0.5.2" 2>&1 | tail -3
rm -rf /root/uv-cache
.venv/bin/python -c "import torch, transformers, fla; print('torch', torch.__version__, 'tf', transformers.__version__, 'fla', fla.__version__, 'cuda', torch.cuda.is_available())"
say VENV_DONE
HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
                  ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")]:
    print(repo, snapshot_download(repo, revision=rev, cache_dir="/dev/shm/hf-hub"), flush=True)
PY
say WEIGHTS_DONE
