#!/usr/bin/env bash
# the 8B sup1k map's eval rows (self-contained copy in v2_sup1k) -> local roots (no mapper weights)
source /root/rs_env.sh
S=/workspace/lambda_OT/kvt/v2_sup1k
RSY="rsync -rl --no-perms --no-owner --no-group --omit-dir-times"
mkdir -p $RS/cache/transfer/1.7B-to-8B $RS/mappers/1.7B-to-8B
timeout 900 $RSY $S/cache/transfer/1.7B-to-8B/ $RS/cache/transfer/1.7B-to-8B/
timeout 300 $RSY --exclude '*.safetensors' --exclude '_*' $S/mappers/1.7B-to-8B/ $RS/mappers/1.7B-to-8B/
for b in $(ls $S/reason); do
  [ -d $S/reason/$b/1.7B-to-8B ] || continue
  mkdir -p $RS/reason/$b/1.7B-to-8B
  timeout 900 $RSY --include '*G2n8sup1k*' --include '_scores/' --include '_scores/*G2n8sup1k*' --exclude '*' $S/reason/$b/1.7B-to-8B/ $RS/reason/$b/1.7B-to-8B/
  echo "ok $b $(ls $RS/reason/$b/1.7B-to-8B | wc -l)"
done
ls $RS/cache/transfer/1.7B-to-8B $RS/mappers/1.7B-to-8B
echo COPY8B_DONE
