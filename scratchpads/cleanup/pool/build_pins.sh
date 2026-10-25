#!/bin/bash
# Pod: pin the exported units and build pool pins on the staging hot root; push serially when asked.
#   bash build_pins.sh <pin>...      (from /root/kvc-test/POOL, synced by podtest.sh)
set -euo pipefail
cd /root/kvc-test/POOL
export KVT_HOT=/root/kvt-ladder-stage KVT_DURABLE=/workspace/kvt PYTHONPATH=/root/kvc-test/POOL HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
PY=/root/kvc/.venv/bin/python
[ -f $KVT_HOT/data/generic-mix-units-v1/MANIFEST.json ] || $PY -m kvt.data.pool pin-units /root/pool_build/out
for p in "$@"; do $PY -m kvt.data.pool build "$p" --cache-dir /root/hf-hub | tail -40; done
