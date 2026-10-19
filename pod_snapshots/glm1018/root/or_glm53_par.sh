#!/bin/bash
# GLM-5.3 via OpenRouter, parallel (2026-10-18): policy answers on Z.AI fp8 (18 rpm, limited) + Sail fp8 (unlimited)
# sharing one raw dir by row claims; DevEval-think + QuALITY-think wholly on Sail fp8 concurrently; ZebraLogic wholly
# on Z.AI fp8 after its policy share. Then the stage-2 contract file.
source /root/or_env.sh
export PYTHONPATH=/opt/kv_cache:$PYTHONPATH
T=/root/or_tools/or_native.py   # = lily 662e9435 tools/or_native.py (pod checkout cannot pull: local edit of glm5_smoke.py)
L=/root/kvt/logs R=/root/kvt/or_policy/glm5.3
$PY $T policy --raw-dir $R --provider z-ai/fp8 --workers 16 --clear-claims > $L/or_glm53_policy_zai.log 2>&1 &
PZ=$!
sleep 20
$PY $T policy --raw-dir $R --provider sail-research/fp8 --workers 48 > $L/or_glm53_policy_sail.log 2>&1 &
PS=$!
$PY $T native --model glm5.3 --bench deveval_think --examples 500 --workers 24 --provider sail-research/fp8 > $L/or_glm53_deveval_think.log 2>&1 &
PD=$!
$PY $T native --model glm5.3 --bench quality_d50q10_think --examples 500 --workers 24 --provider sail-research/fp8 > $L/or_glm53_quality_d50q10_think.log 2>&1 &
PQ=$!
wait $PS
wait $PZ
echo "POLICY_ASKED $(ls $R | grep -c 'json$')/1380"
# resume any rows without a reply (Sail, no claims left behind by a live process now)
$PY $T policy --raw-dir $R --provider sail-research/fp8 --workers 16 --clear-claims >> $L/or_glm53_policy_sail.log 2>&1
$PY $T policy-package --raw-dir $R --out /root/kvt/policy/glm5.3_cap1024.json > $L/or_glm53_package.log 2>&1
echo "POLICY_PACKAGED rc=$?"
$PY $T native --model glm5.3 --bench zebralogic --examples 200 --workers 16 --provider z-ai/fp8 > $L/or_glm53_zebralogic.log 2>&1
echo "NATIVE_DONE zebralogic"
wait $PD; echo "NATIVE_DONE deveval_think"
wait $PQ; echo "NATIVE_DONE quality_d50q10_think"
# second passes: rows that got no reply
$PY $T native --model glm5.3 --bench deveval_think --examples 500 --workers 8 --provider sail-research/fp8 >> $L/or_glm53_deveval_think.log 2>&1
$PY $T native --model glm5.3 --bench quality_d50q10_think --examples 500 --workers 8 --provider sail-research/fp8 >> $L/or_glm53_quality_d50q10_think.log 2>&1
$PY $T native --model glm5.3 --bench zebralogic --examples 200 --workers 8 --provider z-ai/fp8 >> $L/or_glm53_zebralogic.log 2>&1
echo GLM53_DONE
