#!/usr/bin/env bash
# copy existing natives of the remaining plot evals (serial, one reader) into the local roots
source /root/rs_env.sh
L=/workspace/lambda_OT
for b in quality_d50q10_think contractnli_d50q10_think bamboo_paperqa_16k_think longhealth_test_think longbench2_28k_think math500 bcb; do
  for m in 1.7B 4B 8B 14B 32B; do
    s=$L/kvt/reason/$b/native/$m
    timeout 30 test -d $s || continue
    mkdir -p $RS/reason/$b/native/$m
    timeout 900 rsync -rl --no-perms --no-owner --no-group --omit-dir-times $s/ $RS/reason/$b/native/$m/ && echo "ok $b/$m $(ls $s | wc -l) files"
  done
done
for m in 1.7B 4B 8B 14B 32B; do
  for f in hellaswag piqa arc_challenge contractnli_d50q10_abcd bamboo_paperqa_16k_abcd longhealth_test_abcd; do
    if timeout 30 test -f $L/kvt/cache/native/$m/$f.json; then mkdir -p $RS/cache/native/$m; [ -s $RS/cache/native/$m/$f.json ] || timeout 600 cp $L/kvt/cache/native/$m/$f.json $RS/cache/native/$m/$f.json; echo "ok cache $m/$f"; fi
  done
done
echo COPY_REST_DONE
