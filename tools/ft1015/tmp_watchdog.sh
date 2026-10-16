#!/bin/bash
# Disk guard for DevEval scoring (2026-10-16: a generated completion recursively nested /tmp/tmpXXXX/subfolder/... until
# the 30 GB container disk was full). Keeps the harness's default /tmp (a per-job TMPDIR on /dev/shm is noexec and
# turned pymc / ydata-profiling passes into TimeOut). Every 30 s, ONLY when / has < 5 GB free: delete /tmp/tmp*/
# directories that have the runaway's "subfolder" child and are older than 1 minute. Logs every deletion.
LOG=/root/ft1015/logs/tmp_watchdog.log
while [ ! -f /root/ft1015/q/STOPWATCHDOG ]; do
  free=$(df --output=avail -k / | tail -1)
  if [ "$free" -lt 5000000 ]; then
    for d in /tmp/tmp*/; do
      [ -d "$d/subfolder" ] || continue
      find "$d" -maxdepth 0 -mmin +1 | grep -q . || continue
      echo "$(date -u +%FT%TZ) free ${free}k: removing $d" >> $LOG
      nice rm -rf "$d"
    done
  fi
  sleep 30
done
