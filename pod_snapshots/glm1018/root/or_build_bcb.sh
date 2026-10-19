#!/bin/bash
# BCB + math_verify scorer venvs on LOCAL disk (KVT_BCB_ROOT=/root/bcb, /root/b2/mvenv) by tools/bcb_harness.sh, then
# re-pinned to the frozen lists (bcb_venv_freeze.txt / math_mvenv_freeze.txt as constraints) and key-checked vs
# /root/bcb_env/KEYS.json (copied once from /workspace/lambda_OT/kvt/bcb_env).
set -uo pipefail
export KVT_BCB_ROOT=/root/bcb UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4
cd /root/or_code
nice -n 10 bash tools/bcb_harness.sh
echo "HARNESS_RC=$?"
export UV_CACHE_DIR=/root/bcb/uv-cache-fix UV_LINK_MODE=copy
uv pip install -q --python /root/bcb/venv/bin/python -r /root/bcb_env/bcb_venv_freeze.txt 2>&1 | tail -3
uv pip install -q --python /root/b2/mvenv/bin/python -r /root/bcb_env/math_mvenv_freeze.txt 2>&1 | tail -3
rm -rf $UV_CACHE_DIR
KVT_BCB_PYTHON=/root/bcb/venv/bin/python KVT_MV_PYTHON=/root/b2/mvenv/bin/python /opt/or-venv/bin/python - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "/root/or_code")
from kvt import gen_bcb as B, gen_math500 as M
keys = json.loads(Path("/root/bcb_env/KEYS.json").read_text())
for name, py, lst, mod, want in [("bcb", B.BCB_PYTHON, "bcb_hash_dist_info_list.txt", B, keys["bcb_key"]),
                                  ("math", M.MV_PYTHON, "math_hash_dist_info_list.txt", M, keys["math500_key"])]:
    venv = Path(py).parent.parent
    have = sorted(p.name for p in venv.glob("lib/python*/site-packages/*.dist-info"))
    exp = [l.strip() for l in (Path("/root/bcb_env") / lst).read_text().splitlines() if l.strip()]
    k = mod.scorer_key()
    print(f"KEYCHECK {name}: key {k} want {want} -> {'MATCH' if k == want else 'MISMATCH'}; only here "
          f"{sorted(set(have) - set(exp))}; missing {sorted(set(exp) - set(have))}")
PY
echo BUILD_BCB_DONE
