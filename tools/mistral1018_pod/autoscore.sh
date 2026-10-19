#!/bin/bash
# score each generation bench (CPU) once its queue job ends: watches worker_big.log for "end nat_<b>|full_<b>"
# (b in deveval qmsum math500 bcb); all current result files of the bench (natives + pair dir, never _h200 / _unused).
R=/root/m18/reason; done_f=/root/m18/q/autoscore.done; touch $done_f
while true; do
  grep -oE "end (nat|full)_(deveval|qmsum|math500|bcb) rc=[0-9]+" /root/m18/q/worker_big.log | while read -r _ job _; do
    grep -qx "$job" $done_f && continue
    b=${job#*_}
    files=$(ls $R/$b/native/ministral-3B/*.jsonl $R/$b/native/mistral-128B/*.jsonl $R/$b/ministral-3B-to-mistral-128B/*.jsonl 2>/dev/null | grep -v "scores.jsonl")
    echo "$(date -u +%FT%TZ) scoring $job: $(echo $files | wc -w) files" >> /root/m18/logs/autoscore.log
    SCORE_WORKERS=32 bash /root/rs/score_gen.sh $b $files >> /root/m18/logs/score_$job.log 2>&1
    echo "$(date -u +%FT%TZ) scored $job rc=$?" >> /root/m18/logs/autoscore.log
    echo "$job" >> $done_f
  done
  sleep 120
done
