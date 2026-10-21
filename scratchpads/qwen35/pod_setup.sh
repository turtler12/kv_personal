#!/bin/bash
# Qwen3.5 mapper pod (branch qwen35-mapper): venv from the /workspace env artifact (read-only) into /root/kvc/.venv,
# flash-linear-attention + causal-conv1d for the fast Gated DeltaNet kernels (branch-only, not in uv.lock), pinned Qwen3.5
# weights in /dev/shm.
set -uo pipefail
say() { echo "$(date -u +%FT%TZ) $*"; }
cd /root/kvc || exit 1
export KVT_DURABLE=/workspace/kvt
bash scripts/venv/restore_env.sh /root/kvc /root/kvc/.venv
UV_PROJECT_ENVIRONMENT=/root/kvc/.venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy uv sync --locked --extra scorers || { say "uv sync failed"; exit 1; }
UV_CACHE_DIR=/root/uv-cache uv pip install --python /root/kvc/.venv/bin/python "flash-linear-attention==0.5.2" 2>&1 | tail -3
# causal-conv1d: the fused DeltaNet conv kernel (else transformers falls back to a slow torch conv). Prebuilt wheel for
# torch 2.9 / cu12 / cxx11 ABI / cp312 / x86_64 from the GitHub release (PyPI has only an sdist), sha256-pinned.
CC1D=causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
curl -sL --max-time 600 -o "/root/$CC1D" "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/$CC1D"
echo "506b7a7c7d89790340b99bac53be5a292237d71d4ac9f1ef1ac5ad98cdcc30c1  /root/$CC1D" | sha256sum -c - || { say "causal-conv1d wheel sha mismatch"; exit 1; }
UV_CACHE_DIR=/root/uv-cache uv pip install --python /root/kvc/.venv/bin/python --no-deps "/root/$CC1D" 2>&1 | tail -2
rm -rf /root/uv-cache
.venv/bin/python -c "import torch, transformers, fla, causal_conv1d; print('torch', torch.__version__, 'tf', transformers.__version__, 'fla', fla.__version__, 'causal_conv1d', causal_conv1d.__version__, 'cuda', torch.cuda.is_available())"
say VENV_DONE
HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
                  ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")]:
    print(repo, snapshot_download(repo, revision=rev, cache_dir="/dev/shm/hf-hub"), flush=True)
PY
say WEIGHTS_DONE
