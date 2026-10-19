#!/bin/bash
# GLM-4.7-Flash natives via OpenRouter (Venice fp8; ~$2): ZebraLogic 200, QuALITY-think 500, DevEval-think 500
source /root/or_env.sh
L=/root/kvt/logs
cd /opt/kv_cache && git log --oneline -1
$PY tools/or_native.py native --model glm4.7-flash --bench zebralogic --examples 200 --workers 12 > $L/or_flash_zebralogic.log 2>&1 &
$PY tools/or_native.py native --model glm4.7-flash --bench quality_d50q10_think --examples 500 --workers 12 > $L/or_flash_quality.log 2>&1 &
$PY tools/or_native.py native --model glm4.7-flash --bench deveval_think --examples 500 --workers 12 > $L/or_flash_deveval.log 2>&1 &
wait
echo FLASH_DONE
