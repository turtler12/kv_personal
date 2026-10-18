#!/usr/bin/env bash
# Make a FRESH RunPod GPU pod ready: code clone, venv, pinned model weights. Idempotent; run ON the pod:
#   (local)  ssh-add ~/.ssh/id_ed25519_github; scp/ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>
#   (pod)    curl/cat this file or, once cloned: bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B
# Args: registry short names of the models to fetch (kvt/registry.py; default 1.7B 8B).
# Env: KVT_ENV (default /workspace/kvenv-gpu.sh, written below if missing), HF_HUB_CACHE (from that env).
# Why each choice (see CLAUDE.md §2):
#  * code + venv on LOCAL disk (/opt): geesefs can't host .git or hardlinks; the uv cache must be local too
#    (uv on a geesefs cache fails "Operation not permitted") and is deleted afterwards (container disk is 30 GB).
#  * weights in /dev/shm (RAM, usually ~250 GB on H100 pods) downloaded at the PINNED revision: the copy on the
#    volume ($HF_HOME/hub) is unusable (geesefs stored the snapshot symlinks as 0-byte files) and 1.7B+8B (~20 GB)
#    would nearly fill the container disk. /dev/shm is wiped when the pod stops -- re-run this script.
set -euo pipefail
ENV=${KVT_ENV:-/workspace/kvenv-gpu.sh}
if [ ! -f "$ENV" ]; then
  cat > "$ENV" <<'EOF'
# GPU pod env (any fresh RunPod pod on the shared /workspace volume). Written by tools/setup_pod.sh. Source me.
export LOT=/workspace/lambda_OT
export KVT_ROOT=$LOT/kvt
export HF_HOME=$LOT/hf                         # datasets + kvt-raw corpora (needle, evalmatched, domain, fineweb-long)
export HF_HUB_CACHE=/dev/shm/hf-hub            # model weights in RAM (tools/setup_pod.sh downloads pinned revisions)
export HF_DATASETS_OFFLINE=1                   # benchmarks from the volume's datasets cache (Hub rate-limits pods)
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv     # venv on local disk (geesefs can't link)
export UV_CACHE_DIR=/root/uv-cache
export UV_LINK_MODE=copy
export KVT_MAPPER_ROOT=$LOT/kvt/mappers
export KVT_CACHE_ROOT=$LOT/kvt/cache
export KVT_RUN_ROOT=$LOT/kvt/runs
export KVT_PLOT_ROOT=$LOT/kvt/plots
export KVT_QUEUE_DIR=/root/q                   # queue state on LOCAL disk (atomic appends/claims); copy to $LOT before stopping
export KVT_SHARED_LOCK=$KVT_QUEUE_DIR/shared.lock
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/opt/kv_cache/research
EOF
  echo "wrote $ENV"
fi
source "$ENV"
mkdir -p ~/.ssh "$KVT_QUEUE_DIR" "$HF_HUB_CACHE"
ssh-keygen -F '[ssh.github.com]:443' >/dev/null || ssh-keyscan -p 443 ssh.github.com >> ~/.ssh/known_hosts 2>/dev/null
C=/opt/kv_cache
REPO=ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git
if [ -d $C/.git ]; then
  git -C $C pull -q --ff-only $REPO lily || echo "WARN: resolve git state manually"
else
  git clone -q --filter=blob:none --no-checkout -b lily $REPO $C
  git -C $C sparse-checkout init --cone
  git -C $C sparse-checkout set kvt research configs docs tests tools sweeps
  git -C $C checkout -q lily
fi
cd $C
[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] || { uv sync -q --project research/kv-transfer --locked; rm -rf "$UV_CACHE_DIR"; }
MODELS=${*:-1.7B 8B}
"$UV_PROJECT_ENVIRONMENT/bin/python" - $MODELS <<'EOF'
import sys
from huggingface_hub import snapshot_download
from kvt.registry import REGISTRY
for name in sys.argv[1:]:
    p = REGISTRY[name]
    # never the Mistral-format duplicate weights (consolidated*.safetensors: +133 GB for mistral-128B)
    print(name, snapshot_download(p.model_id, revision=p.revision, allow_patterns=["*.json", "*.safetensors", "*.txt",
                                                                                   "*.jinja"],
                                  ignore_patterns=["consolidated*"]), flush=True)
EOF
"$UV_PROJECT_ENVIRONMENT/bin/python" -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
df -h / /dev/shm | tail -2
echo "READY code=$C venv=$UV_PROJECT_ENVIRONMENT env=$ENV  (queue: touch \$KVT_QUEUE_DIR/ARTIFACTS_READY on a fresh queue)"
