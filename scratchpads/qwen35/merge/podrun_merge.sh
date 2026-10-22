#!/bin/bash
# scratchpads/qwen35/podrun.sh for the qwen35-lily-merge worktree (~/kv_cache_q35merge): same pod, venv and env, its
# own ids only (MERGE*, LILYBASE; never S2RUN / DECODE: rsync --delete into /root/kvc-q35/<id>). SRC overrides the
# synced tree (e.g. a clean `git archive` of lily for the baseline test run).
#   bash scratchpads/qwen35/merge/podrun_merge.sh <id> <command...>
set -euo pipefail
ID=$1; shift
case "$ID" in S2RUN|DECODE|SAMPLING*|TRAIN|ZEBRA|q35s1fix) echo "refusing id $ID (used by running jobs)"; exit 2;; esac
POD="root@216.243.220.202"; PORT=11157; KEY=~/.ssh/id_ed25519
SRC=${SRC:-/home/xiaoqingsun004/kv_cache_q35merge}
DST=/root/kvc-q35/$ID
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-q35-%r@%h:%p -o ControlPersist=30m -p $PORT -i $KEY"
$SSH $POD "mkdir -p $DST/scratchpads"
rsync -rltz --no-owner --no-group --no-perms --delete -e "$SSH" --exclude .venv --exclude __pycache__ --exclude '*.pyc' \
  $SRC/kvt $SRC/configs $SRC/tests $SRC/scripts $SRC/pyproject.toml $SRC/uv.lock $POD:$DST/
PADS=$(for d in qwen35 cleanup; do [ -d $SRC/scratchpads/$d ] && echo $SRC/scratchpads/$d; done)
[ -n "$PADS" ] && rsync -rltz --no-owner --no-group --no-perms --delete -e "$SSH" --exclude __pycache__ $PADS $POD:$DST/scratchpads/
CMD=$(printf '%q ' "$@")
$SSH $POD "cd $DST && ln -sfn /root/kvc/.venv .venv && export HF_HUB_CACHE=/dev/shm/hf-hub HF_DATASETS_OFFLINE=1 KVT_HOT=/root/kvt-q35/$ID KVT_DURABLE=/root/kvt-q35/$ID/durable PYTHONPATH=$DST OMP_NUM_THREADS=16 && mkdir -p \$KVT_HOT && timeout 5400 $CMD"
