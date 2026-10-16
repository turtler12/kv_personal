#!/bin/bash
# DevEval scoring on one harness copy: HARNESS (default /root/deveval) -- one scorer per copy at a time (flock on local
# disk; kvt.gen_deveval's HarnessLock also serialises each copy). Copies (/dev/shm/deveval_c*) = cp -a of /root/deveval,
# validated against the original's scores (reports/1015_finetune_vs_transfer.md).
source /root/kvenv-gpu.sh
cd /opt/kv_cache
H=${HARNESS:-/root/deveval}
export KVT_DEVEVAL_HARNESS=$H KVT_DEVEVAL_ROOT=/root/deveval_work/logs_local OMP_NUM_THREADS=4 KVT_DEVEVAL_TMPDIR=/dev/shm/ft1015_harness_tmp
exec flock /root/ft1015/score$(echo $H | tr / _).lock /opt/kv-venv/bin/python -m kvt.gen_deveval score "$@" --workers ${WORKERS:-16} --retry-workers 8
