#!/bin/bash
# DevEval harness -> /root/deveval + /root/deveval-venv (py3.9) from the LOCAL kvt-raw (tools/deveval_harness.sh)
set -euo pipefail
source /root/rs/scorer_env.sh
cd /opt/kv_cache
nice -n 10 bash tools/deveval_harness.sh /root/deveval /root/deveval-venv
echo BUILD_DEVEVAL_RC=$?
