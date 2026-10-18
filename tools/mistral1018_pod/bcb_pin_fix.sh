#!/bin/bash
# BCB venv: re-pin the unpinned helper deps that drifted since the 10-17 build to bcb_venv_freeze.txt (README recipe:
# use the freeze as constraints), then re-check both scorer keys.
set -euo pipefail
source /root/rs/scorer_env.sh
export UV_CACHE_DIR=/root/bcb/uv-cache-fix UV_LINK_MODE=copy
uv pip install -q --python /root/bcb/venv/bin/python -c /root/rs/bcb_env/bcb_venv_freeze.txt \
  certifi httpcore2 httpx2 smart-open
rm -rf "$UV_CACHE_DIR"
/root/bcb/venv/bin/python -c "import bigcodebench.eval, bigcodebench.sanitize, numpy, pandas, sklearn, httpx2, smart_open, certifi; print('bcb venv ok', numpy.__version__)"
/opt/kv-venv/bin/python /root/rs/bcb_keycheck.py
