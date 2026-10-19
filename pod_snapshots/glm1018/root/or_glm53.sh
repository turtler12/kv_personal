#!/bin/bash
# GLM-5.3 via OpenRouter (Z.AI fp8; 18 rpm shared): policy answers -> contract file, then ZebraLogic, DevEval, QuALITY
source /root/or_env.sh
export PYTHONPATH=/opt/kv_cache:$PYTHONPATH
T=/root/or_tools/or_native.py   # = lily 68f92830 tools/or_native.py (the pod checkout cannot pull: local edit of tools/glm5_smoke.py)
L=/root/kvt/logs
$PY $T policy --raw-dir /root/kvt/or_policy/glm5.3 --workers 24 > $L/or_glm53_policy.log 2>&1
$PY $T policy --raw-dir /root/kvt/or_policy/glm5.3 --workers 8 >> $L/or_glm53_policy.log 2>&1   # resume any no-reply rows
$PY $T policy-package --raw-dir /root/kvt/or_policy/glm5.3 --out /root/kvt/policy/glm5.3_cap1024.json > $L/or_glm53_package.log 2>&1
echo "POLICY_PACKAGED rc=$?"
for b in "zebralogic 200" "deveval_think 500" "quality_d50q10_think 500"; do
  set -- $b
  $PY $T native --model glm5.3 --bench $1 --examples $2 --workers 24 > $L/or_glm53_$1.log 2>&1
  $PY $T native --model glm5.3 --bench $1 --examples $2 --workers 8 >> $L/or_glm53_$1.log 2>&1   # resume no-reply rows
  echo "NATIVE_DONE $1"
done
echo GLM53_DONE
