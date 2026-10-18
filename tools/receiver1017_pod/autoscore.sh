#!/usr/bin/env bash
# 1017 auto-scorer (CPU): every 5 min score every NEW generation-bench result file of this study that has been quiet
# >= 3 min (scorers skip rows already scored under the current key, so re-runs are cheap). touch /root/rs/q/STOPSCORE4.
source /root/rs_env.sh
export CUDA_VISIBLE_DEVICES=
P=/opt/kv-venv/bin/python
R=/root/rs/reason
L=/root/rs/logs/autoscore.log
quiet() { [ $# -gt 0 ] || return 0; find "$@" -maxdepth 1 \( -name 'full-*.jsonl' -o -name 'A-_B@*.jsonl' \) 2>/dev/null | grep -v scores | while read f; do [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 180 ] && echo "$f"; done; }
while [ ! -f /root/rs/q/STOPSCORE4 ]; do
  dirs() { case $1 in *_think) N="native/1.7B native/4B native/8B native/14B native/32B";; *) N="native/14B native/32B";; esac; for d in $N 1.7B-to-4B 1.7B-to-8B 1.7B-to-14B 1.7B-to-32B 4B-to-8B 4B-to-14B 4B-to-32B; do [ -d $R/$1/$d ] && echo $R/$1/$d; done; }
  F=$(quiet $(dirs deveval)); [ -n "$F" ] && $P -m kvt.gen_deveval score $F --workers 12 --retry-workers 6 >> $L 2>&1
  F=$(quiet $(dirs deveval_think)); [ -n "$F" ] && $P -m kvt.gen_deveval score $F --workers 12 --retry-workers 6 >> $L 2>&1
  F=$(quiet $(dirs bcb_think)); [ -n "$F" ] && SCORE_WORKERS=16 bash /root/rs/score_gen.sh bcb $F >> $L 2>&1
  F=$(quiet $(dirs math500)); [ -n "$F" ] && SCORE_WORKERS=16 bash /root/rs/score_gen.sh math500 $F >> $L 2>&1
  F=$(quiet $(dirs bcb)); [ -n "$F" ] && SCORE_WORKERS=16 bash /root/rs/score_gen.sh bcb $F >> $L 2>&1
  F=$(quiet $(dirs qmsum)); for f in $F; do $P tools/qmsum_score.py judge --file $f --workers 8 >> $L 2>&1; done
  echo "$(date -u +%FT%TZ) pass done" >> $L
  sleep 300
done
