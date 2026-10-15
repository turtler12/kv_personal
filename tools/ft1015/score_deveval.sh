#!/bin/bash
# One DevEval scorer at a time (flock on local disk; kvt.gen_deveval's HarnessLock also serialises the harness).
source /root/kvenv-gpu.sh
cd /opt/kv_cache
export KVT_DEVEVAL_ROOT=/root/deveval_work/logs_local OMP_NUM_THREADS=8
exec flock /root/ft1015/score.lock /opt/kv-venv/bin/python -m kvt.gen_deveval score "$@" --workers 16 --retry-workers 8
