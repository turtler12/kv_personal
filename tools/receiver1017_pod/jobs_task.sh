#!/usr/bin/env bash
# usage: jobs_task.sh <M> <gpu> : the 1013 ZebraLogic task-KVLingo recipe (rc-d20f4e599ee7) with decode = M:
# M's own thinking traces on zebralogic_task_{train,val} (seed 0, max-new 1088 in a 4096-allocated run, batch 32 =
# auto_batch at 4096 on an H200), the fit, then ZebraLogic 474 (200 eval + fresh 274) for the task map.
M=$1; G=$2
P=/opt/kv-venv/bin/python
T="$P -m kvt.reason --prefill 1.7B --decode $M --arms B --max-new 1088 --alloc-new 4096 --seed 0 --batch 32"
{
printf 'tr%s_train\t%s\n' $M "$T --bench zebralogic_task_train --examples 465"
printf 'tr%s_val\t%s\n' $M "$T --bench zebralogic_task_val --examples 52"
printf 'fit_task_%s\t%s\n' $M "KVT_TEACHER_STORE=off $P -m kvt learn --prefill 1.7B --decode $M --run-config /opt/kv_cache/sweeps/1013_task_zebralogic_kvlingo.json --fit-device cuda:0"
printf 'mtask%s_zebra474\t%s\n' $M "$P -m kvt.reason --prefill 1.7B --decode $M --cfg rc-d20f4e599ee7 --bench zebralogic --examples 474 --batch auto --retry-oob-from 4096 --max-new 8192"
} > /root/rs/q/tmp_task_$M.txt
flock /root/rs/q/lock$G -c "cat /root/rs/q/tmp_task_$M.txt >> /root/rs/q/gpu$G.txt"
cut -f1 /root/rs/q/gpu$G.txt
