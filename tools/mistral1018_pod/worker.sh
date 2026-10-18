#!/usr/bin/env bash
# worker: pops "name<TAB>cmd" lines from /root/m18/q/<Q>.txt and runs them with CUDA_VISIBLE_DEVICES=<DEVS>.
# usage: setsid nohup bash /root/rs/worker.sh <Q> <DEVS> &   ; stop after the current job: touch /root/m18/q/STOP_<Q>
Q=$1; DEVS=$2; D=/root/m18/q; L=/root/m18/logs
touch $D/$Q.txt
while true; do
  [ -f $D/STOP_$Q ] && { echo "$(date -u +%FT%TZ) stop" >> $D/worker_$Q.log; exit 0; }
  if [ ! -s $D/$Q.txt ]; then sleep 15; continue; fi
  line=$(flock $D/lock_$Q -c "head -n1 $D/$Q.txt; sed -i 1d $D/$Q.txt")
  [ -z "$line" ] && continue
  name=${line%%$'\t'*}; cmd=${line#*$'\t'}
  echo "$(date -u +%FT%TZ) start $name" >> $D/worker_$Q.log
  ( source /root/rs/rs_env.sh; export CUDA_VISIBLE_DEVICES=$DEVS; bash -c "$cmd" ) > $L/$name.log 2>&1
  echo "$(date -u +%FT%TZ) end $name rc=$?" >> $D/worker_$Q.log
done
