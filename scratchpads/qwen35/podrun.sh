#!/bin/bash
# Run a command for the CURRENT qwen35-mapper worktree on the Qwen3.5 pod (2x H100 80GB), without git.
#   bash scratchpads/qwen35/podrun.sh <id> <command...>     e.g. ... podrun.sh q35 .venv/bin/python -m pytest tests/models_qwen35 -q
# Syncs kvt configs tests scripts pyproject uv.lock scratchpads/qwen35 to /root/kvc-q35/<id>/ (one shared ssh
# connection, compressed), links the pod venv (/root/kvc/.venv: torch 2.9.1, tf 5.20.1, fla 0.5.2) and runs there with
# private KVT_HOT / KVT_DURABLE (never /workspace/kvt). Weights: HF_HUB_CACHE=/dev/shm/hf-hub.
set -euo pipefail
ID=$1; shift
POD="root@216.243.220.202"; PORT=11157; KEY=~/.ssh/id_ed25519
SRC=/home/xiaoqingsun004/kv_cache_qwen35
DST=/root/kvc-q35/$ID
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-q35-%r@%h:%p -o ControlPersist=30m -p $PORT -i $KEY"
$SSH $POD "mkdir -p $DST/scratchpads"
rsync -rltz --no-owner --no-group --no-perms --delete -e "$SSH" --exclude .venv --exclude __pycache__ --exclude '*.pyc' \
  $SRC/kvt $SRC/configs $SRC/tests $SRC/scripts $SRC/pyproject.toml $SRC/uv.lock $POD:$DST/
rsync -rltz --no-owner --no-group --no-perms --delete -e "$SSH" $SRC/scratchpads/qwen35 $SRC/scratchpads/cleanup $POD:$DST/scratchpads/
CMD=$(printf '%q ' "$@")
$SSH $POD "cd $DST && ln -sfn /root/kvc/.venv .venv && export HF_HUB_CACHE=/dev/shm/hf-hub HF_DATASETS_OFFLINE=1 KVT_HOT=/root/kvt-q35/$ID KVT_DURABLE=/root/kvt-q35/$ID/durable PYTHONPATH=$DST OMP_NUM_THREADS=16 && mkdir -p \$KVT_HOT && timeout 5400 $CMD"
