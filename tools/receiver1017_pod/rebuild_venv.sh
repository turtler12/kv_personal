#!/usr/bin/env bash
# kill the stalled setup_pod.sh / uv sync (by PID, from setup.log owner), rebuild the venv with visible progress
kill -TERM -- -735 2>/dev/null; kill -TERM 741 735 2>/dev/null
sleep 3
kill -KILL 741 2>/dev/null
rm -rf /root/uv-cache/.tmp*
cd /opt/kv_cache
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=60 UV_CONCURRENT_DOWNLOADS=4
uv sync -v --project research/kv-transfer --locked 2>&1 | grep -vE "^DEBUG.*(Selecting|Searching|Found|Using)" 
echo "UVSYNC_RC=${PIPESTATUS[0]}"
/opt/kv-venv/bin/python -c "import torch; print('torch', torch.__version__, torch.cuda.device_count())"
