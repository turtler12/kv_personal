#!/bin/bash
# Rebuild the H200 dev pod after a restart (container disk and /dev/shm wiped; /workspace kept). Run ON the pod, after
# podtest-style syncing the working tree to /root/kvc:  setsid nohup bash /root/kvc/scratchpads/cleanup/pod_bootstrap.sh > /root/bootstrap.log 2>&1 &
# 1. venv: restore the lock-keyed env artifact from /workspace/kvt/envs into /root/kvc/.venv (no PyPI), uv sync the delta.
# 2. weights: pinned revisions via `kvt weights` (shm models -> /dev/shm/hf-hub, disk models -> /root/kvt/_hot/weights,
#    which podtest.sh links into every agent's KVT_HOT). Qwen pair first: the perf runs need only 1.7B and 8B.
# 3. tokenizer + config files of every model into /root/hf-hub (podtest's HF_HUB_CACHE).
# From the lead VM also copy the reference trees the golden tests read: rsync -rlt ~/kvt_ref ~/kvt_data_ref root@<pod>:/root/
set -uo pipefail
say() { echo "$(date -u +%FT%TZ) $*"; }
cd /root/kvc || exit 1
export KVT_DURABLE=/workspace/kvt KVT_HOT=/root/kvt HF_HUB_DISABLE_PROGRESS_BARS=1 HF_DATASETS_OFFLINE=1

bash scripts/venv/restore_env.sh /root/kvc /root/kvc/.venv
UV_PROJECT_ENVIRONMENT=/root/kvc/.venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy uv sync --locked --extra scorers \
  || { say "uv sync failed"; exit 1; }
rm -rf /root/uv-cache
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
say VENV_DONE

for m in qwen3-1.7b qwen3-8b qwen3-0.6b qwen3-4b ernie-0.3b ministral-3b glm4.7-flash; do
  .venv/bin/python -m kvt weights --model "$m" || say "weights $m FAILED"
done
.venv/bin/python scratchpads/cleanup/pod_tokenizers.py   # tokenizer/config files the tests read from /root/hf-hub
say BOOTSTRAP_DONE
