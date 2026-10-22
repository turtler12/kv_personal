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
# KVT_TEST_POD / KVT_TEST_PORT pick another pod (default: the 4x H200 TP pod 213.181.111.140:10759, 2026-10-22 night; the B300 was stopped).
POD="${KVT_TEST_POD:-root@213.181.111.140}"; PORT="${KVT_TEST_PORT:-10759}"; KEY=~/.ssh/id_ed25519
SRC="${KVT_TEST_SRC:-$(cd "$(dirname "$0")/../.." && pwd)}"   # the checkout this script lives in (lily or a worktree)
DST=/root/kvc-test/$ID
# The lead VM -> pod link is slow and lossy (~30-250 KB/s per TCP connection): reuse ONE ssh connection, compress, and
# seed a new agent dir from the pod's own /root/kvc copy so only changed files cross the link.
SSH="ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-pod-%r@%h:%p -o ControlPersist=30m -p $PORT -i $KEY"
$SSH $POD "mkdir -p $DST && if [ ! -d $DST/kvt ]; then cp -a /root/kvc/kvt /root/kvc/configs /root/kvc/tests /root/kvc/scripts /root/kvc/pyproject.toml /root/kvc/uv.lock $DST/ 2>/dev/null; mkdir -p $DST/scratchpads/cleanup && cp -a /root/kvc/scratchpads/cleanup/legacy_rc $DST/scratchpads/cleanup/ 2>/dev/null; fi; true"
rsync -rltz --no-owner --no-group --no-perms --delete -e "$SSH" --exclude .venv --exclude __pycache__ --exclude '*.pyc' \
  $SRC/kvt $SRC/configs $SRC/tests $SRC/scripts $SRC/pyproject.toml $SRC/uv.lock $POD:$DST/
rsync -rltRz --no-owner --no-group --no-perms --delete -e "$SSH" \
  $SRC/./scratchpads/cleanup/legacy_rc $POD:$DST/   # tests/config/test_presets.py reads the legacy run configs
CMD=$(printf '%q ' "$@")
$SSH $POD "cd $DST && V=/root/kvt/_hot/venv && { [ -d \$V ] || V=/root/kvc/.venv; } && ln -sfn \$V .venv && export HF_HUB_CACHE=/root/hf-hub HF_DATASETS_OFFLINE=1 KVT_HOT=/root/kvt-test/$ID KVT_DURABLE=/root/kvt-test/$ID/durable PYTHONPATH=$DST OMP_NUM_THREADS=16 && mkdir -p \$KVT_HOT/_hot /root/kvt/_hot/weights && ln -sfn /root/kvt/_hot/weights \$KVT_HOT/_hot/weights && timeout 3000 $CMD"
