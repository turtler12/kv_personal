#!/bin/bash
# Run tests (or any command) for the CURRENT working tree on this VM on the H200 dev pod, without git.
# Usage: bash scratchpads/cleanup/podtest.sh <agent-id> <command...>
#   e.g. bash scratchpads/cleanup/podtest.sh R2-gqa .venv/bin/python -m pytest tests/models_gqa -q -x
# It syncs kvt/ configs/ tests/ scripts/ pyproject.toml scratchpads/cleanup/legacy_rc/ (no data, no .venv) to /root/kvc-test/<agent-id>/ on the pod,
# links the pod's verified venv, and runs the command there with KVT_HOT/KVT_DURABLE pointing at private scratch dirs.
# The pod: 1x H200 (141 GB), 96 CPUs, 2 TB RAM. Weights: /dev/shm/hf-hub (shm models), /root/kvt/_hot/weights (disk models,
# linked into each agent's KVT_HOT). After a pod restart run pod_bootstrap.sh first.
set -euo pipefail
ID=$1; shift
POD="root@213.181.111.152"; PORT=13947; KEY=~/.ssh/id_ed25519
SRC=/home/xiaoqingsun004/kv_cache
DST=/root/kvc-test/$ID
ssh -o BatchMode=yes -p $PORT -i $KEY $POD "mkdir -p $DST"
rsync -rlt --no-owner --no-group --no-perms --delete -e "ssh -o BatchMode=yes -p $PORT -i $KEY" --exclude .venv --exclude __pycache__ --exclude '*.pyc' \
  $SRC/kvt $SRC/configs $SRC/tests $SRC/scripts $SRC/pyproject.toml $SRC/uv.lock $POD:$DST/
rsync -rltR --no-owner --no-group --no-perms --delete -e "ssh -o BatchMode=yes -p $PORT -i $KEY" \
  $SRC/./scratchpads/cleanup/legacy_rc $POD:$DST/   # tests/config/test_presets.py reads the legacy run configs
CMD=$(printf '%q ' "$@")
ssh -o BatchMode=yes -p $PORT -i $KEY $POD "cd $DST && ln -sfn /root/kvc/.venv .venv && export HF_HUB_CACHE=/root/hf-hub HF_DATASETS_OFFLINE=1 KVT_HOT=/root/kvt-test/$ID KVT_DURABLE=/root/kvt-test/$ID/durable PYTHONPATH=$DST OMP_NUM_THREADS=16 && mkdir -p \$KVT_HOT/_hot /root/kvt/_hot/weights && ln -sfn /root/kvt/_hot/weights \$KVT_HOT/_hot/weights && timeout 3000 $CMD"
