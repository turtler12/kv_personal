#!/bin/bash
set -uo pipefail
source /root/scorer_env.sh
nice -n 10 bash tools/deveval_harness.sh /root/deveval /root/deveval-venv
echo BUILD_DEVEVAL_RC=$?
