#!/usr/bin/env bash
# 1017 per-GPU worker: pops "name<TAB>cmd" lines from /root/rs/q/gpu<G>.txt (flock on local disk) and runs them in order
# with CUDA_VISIBLE_DEVICES=<G>. touch /root/rs/q/STOP<G> to stop after the current job. Logs /root/rs/logs/<name>.log.
G=$1
Q=/root/rs/q; L=/root/rs/logs
mkdir -p $Q $L
touch $Q/gpu$G.txt
while true; do
  [ -f $Q/STOP$G ] && { echo "$(date -u +%FT%TZ) stop" >> $Q/worker$G.log; exit 0; }
  line=$(flock $Q/lock$G -c "head -n1 $Q/gpu$G.txt; sed -i 1d $Q/gpu$G.txt")
  if [ -z "$line" ]; then sleep 20; continue; fi
  name=${line%%$'\t'*}; cmd=${line#*$'\t'}
  echo "$(date -u +%FT%TZ) start $name" >> $Q/worker$G.log
  ( source /root/rs_env.sh; export CUDA_VISIBLE_DEVICES=$G; bash -c "$cmd" ) > $L/$name.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) end $name rc=$rc" >> $Q/worker$G.log
done
