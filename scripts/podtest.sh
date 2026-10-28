#!/bin/bash
# Run a command (usually pytest) for THIS working tree on a pod, CPU only (GPUs hidden), without git.
#   bash scripts/podtest.sh <id> <cmd...>     e.g. bash scripts/podtest.sh wp1 python -m pytest tests/pipeline -x -n 8
# Pod: first line of ~/.config/kvt/pods (or KVT_POD=<name>). Full log: /root/kvt-test/<id>.log on the pod.
set -euo pipefail
ID=$1; shift
read -r -a ALL < <(grep -v '^#' ~/.config/kvt/pods | grep "^${KVT_POD:-}" | head -1 | cut -d' ' -f2-)
SSHA=()   # the line's ssh args, without its reserved= / banned tags (a CPU test may use a reserved pod)
for a in "${ALL[@]}"; do
  case "$a" in banned|banned=*) echo "podtest: that pod is banned in ~/.config/kvt/pods (KVT_POD=<name>)" >&2; exit 3 ;;
    reserved=?*) ;; *) SSHA+=("$a") ;; esac
done
HOST=${SSHA[-1]}; unset 'SSHA[-1]'
RSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=30m ${SSHA[*]}"
SSH="$RSH $HOST"
SRC="$(git rev-parse --show-toplevel)"
DST=/root/kvc-test/$ID
$SSH "mkdir -p $DST && [ -d $DST/kvt ] || cp -a /root/kvc_test/. $DST/"
rsync -rltz --delete -e "$RSH" --exclude .git --exclude .venv --exclude __pycache__ --exclude '*.pyc' --exclude .claude \
  --exclude weights --exclude final_plots --exclude reports "$SRC/kvt" "$SRC/configs" "$SRC/tests" "$SRC/scripts" "$SRC/docs" "$SRC/CLAUDE.md" \
  $( [ -d "$SRC/kvt_vllm" ] && echo "$SRC/kvt_vllm" ) "$SRC/pyproject.toml" "$SRC/uv.lock" "$HOST:$DST/"
rsync -rltRz -e "$RSH" "$SRC/./scratchpads/cleanup/legacy_rc" "$HOST:$DST/" 2>/dev/null || true
CMD=$(printf '%q ' "$@")
$SSH "cd $DST && export PATH=/root/kvt/_hot/venv/bin:\$PATH CUDA_VISIBLE_DEVICES= HF_HUB_CACHE=/dev/shm/hf-hub HF_DATASETS_OFFLINE=1 \
  KVT_HOT=/root/kvt-test/$ID KVT_DURABLE=/root/kvt-test/$ID/durable PYTHONPATH=$DST OMP_NUM_THREADS=2 && mkdir -p \$KVT_HOT/_hot && \
  timeout 3000 $CMD > /root/kvt-test/$ID.log 2>&1; rc=\$?; tail -n 40 /root/kvt-test/$ID.log; echo \"[podtest rc=\$rc, full log /root/kvt-test/$ID.log]\"; exit \$rc"
