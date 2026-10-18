#!/usr/bin/env bash
# usage: jobs_think.sh <gpu> <what...> ; what in: n1.7B nM (native M) mM (1.7B->M generic map; 8B = file:G2n8sup1k)
G=$1; shift
P=/opt/kv-venv/bin/python
out=/root/rs/q/tmp_think_$G.txt; : > $out
for w in "$@"; do
  for b in deveval_think bcb_think; do
    base="$P -m kvt.reason --bench $b --examples 500 --batch auto --retry-oob-from 4096 --max-new 8192"
    case $w in
      n1.7B) printf '%s_%s\t%s\n' $w $b "$base --prefill 1.7B --decode 8B --arms A" >> $out ;;
      n*) printf '%s_%s\t%s\n' $w $b "$base --prefill 1.7B --decode ${w#n} --arms B" >> $out ;;
      m8B) printf '%s_%s\t%s\n' $w $b "KVT_REASON_MAPPER_ROOT=/root/rs/maps8B $base --prefill 1.7B --decode 8B --cfg file:G2n8sup1k" >> $out ;;
      m*) printf '%s_%s\t%s\n' $w $b "$base --prefill 1.7B --decode ${w#m} --cfg rc-8660e1807241" >> $out ;;
    esac
  done
done
flock /root/rs/q/lock$G -c "cat $out >> /root/rs/q/gpu$G.txt"
cut -f1 /root/rs/q/gpu$G.txt | tr '\n' ' '; echo
