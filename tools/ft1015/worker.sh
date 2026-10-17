#!/bin/bash
# 1015 fine-tune vs transfer: one worker per GPU. Takes jobs (lines "id<TAB>cmd") from $Q/gpu<G>.txt first, then from the
# shared $Q/any.txt (claimed under flock); runs each with CUDA_VISIBLE_DEVICES=<G> (commands use --device cuda:0).
# A job starts only when the GPU has >= MIN_FREE_MB free (another agent may hold it). STOP<G> / STOP stop after the
# current job. Done markers: $Q/done/<id> (exit code). Local disk only.
G=$1
Q=${FT_Q:-/root/ft1015/q}
MIN_FREE_MB=${MIN_FREE_MB:-120000}
mkdir -p $Q/done $Q/run /root/ft1015/logs
source /root/kvenv-gpu.sh
cd /opt/kv_cache
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
pick() {  # first line of $1 whose id is neither done nor running
  [ -f "$1" ] || return
  while IFS= read -r l; do
    [ -z "$l" ] && continue; [ "${l:0:1}" = "#" ] && continue
    id=${l%%$'\t'*}
    [ -f $Q/done/$id ] || [ -f $Q/run/$id ] || { echo "$l"; return; }
  done < "$1"
}
while true; do
  [ -f $Q/STOP$G ] || [ -f $Q/STOP ] && exit 0
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | tr -d ' ')
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G | tr -d ' ')
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | grep -c "$uuid")
  # only an EMPTY GPU (no compute process of anyone: other agents' diagnostics have priority)
  if [ "${free:-0}" -lt "$MIN_FREE_MB" ] || [ "${busy:-1}" -gt 0 ]; then sleep 60; continue; fi
  # disk guard (2026-10-16 ENOSPC incident): no new job while / has < MIN_DISK_GB free (checkpoints are ~3.4 GB each)
  disk=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  if [ "${disk:-0}" -lt "${MIN_DISK_GB:-30}" ]; then
    echo "=== $(date -u +%FT%TZ) disk guard: / has ${disk} GB free < ${MIN_DISK_GB:-30} GB, waiting" >> $Q/worker$G.log; sleep 300; continue
  fi
  exec 9>$Q/claim.lock; flock 9
  line=$(pick $Q/gpu$G.txt); [ -z "$line" ] && line=$(pick $Q/any.txt)
  if [ -n "$line" ]; then id=${line%%$'\t'*}; echo "gpu$G $(date -u +%FT%TZ)" > $Q/run/$id; fi
  flock -u 9
  if [ -z "$line" ]; then sleep 20; continue; fi
  cmd=${line#*$'\t'}
  echo "=== $(date -u +%FT%TZ) START $id :: $cmd" >> $Q/worker$G.log
  bash -c "$cmd" > /root/ft1015/logs/$id.log 2>&1; rc=$?
  echo "=== $(date -u +%FT%TZ) END rc=$rc $id" >> $Q/worker$G.log
  echo $rc > $Q/done/$id; rm -f $Q/run/$id
done
