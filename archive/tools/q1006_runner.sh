#!/usr/bin/env bash
# 1006 sweep runner (one H100). Runs $Q/jobs.txt lines "<id>\t<timeout_s>\t<command>" top to bottom,
# skipping ids already in $Q/done.txt; re-reads after every job; idles (30 s polls) when nothing is
# pending; exits only when $Q/STOP exists. Each job gets its own process group (setsid) so it can be
# stopped early:  kill -TERM -- -$(cut -f2 $Q/current)    (records rc=143, runner moves on)
# Cancel a pending job: printf '<id>\tcancelled\t-\n' >> $Q/done.txt
source /lambda/nfs/OT/kvenv.sh
cd ~/kv_cache
export PYTHONUNBUFFERED=1
Q=/lambda/nfs/OT/kvt/q1006
mkdir -p $Q/logs; touch $Q/jobs.txt $Q/done.txt
while [ ! -f $Q/STOP ]; do
  line=$(awk -F'\t' 'FILENAME==ARGV[1]{d[$1]=1;next} !/^#/ && NF>=3 && !($1 in d){print; exit}' $Q/done.txt $Q/jobs.txt)
  if [ -z "$line" ]; then sleep 30; continue; fi
  id=$(printf '%s' "$line" | cut -f1); t=$(printf '%s' "$line" | cut -f2); cmd=$(printf '%s' "$line" | cut -f3-)
  echo "$(date -u +%FT%TZ) START $id" >> $Q/runner.log
  setsid timeout "$t" bash -c "$cmd" > $Q/logs/$id.log 2>&1 &
  pid=$!; printf '%s\t%s\t%s\n' "$id" "$pid" "$(date -u +%FT%TZ)" > $Q/current
  wait $pid; rc=$?
  printf '%s\t%s\t%s\n' "$id" "$rc" "$(date -u +%FT%TZ)" >> $Q/done.txt
  echo "$(date -u +%FT%TZ) END $id rc=$rc" >> $Q/runner.log
  rm -f $Q/current
done
echo "$(date -u +%FT%TZ) STOPPED" >> $Q/runner.log
