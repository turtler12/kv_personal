#!/bin/bash
# BCB venv (/root/bcb/venv, py3.10.18 = system python as the original builder) + math venv (/root/b2/mvenv, py3.12.3)
# via tools/bcb_harness.sh (the venvs are pre-created with the system interpreters; the script skips existing venvs)
set -euo pipefail
source /root/rs/scorer_env.sh
mkdir -p /root/bcb /root/b2
[ -x /root/bcb/venv/bin/python ] || uv venv -q --python /usr/bin/python3.10 /root/bcb/venv
[ -x /root/b2/mvenv/bin/python ] || uv venv -q --python /usr/bin/python3.12 /root/b2/mvenv
cd /opt/kv_cache
export UV_HTTP_TIMEOUT=120
nice -n 10 bash tools/bcb_harness.sh
echo BUILD_BCB_RC=$?
