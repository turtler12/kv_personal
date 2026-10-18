#!/usr/bin/env bash
# venv /opt/kv-venv from uv.lock with a LOCAL uv cache; logs to /root/rs/logs/venv.log
cd /opt/kv_cache
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=60
uv sync --project research/kv-transfer --locked 2>&1 | tail -20
echo "SYNC_RC=${PIPESTATUS[0]}"
