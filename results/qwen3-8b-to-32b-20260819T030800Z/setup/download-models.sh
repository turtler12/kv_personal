#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/home/ubuntu/kv-transfer-local/huggingface
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
PY=/home/ubuntu/kv_cache/research/kv-transfer/.venv/bin/python
"$PY" - <<'PY'
from huggingface_hub import snapshot_download
models=[
 ("Qwen/Qwen3-8B","b968826d9c46dd6066d109eabc6255188de91218"),
 ("Qwen/Qwen3-32B","9216db5781bf21249d130ec9da846c4624c16137"),
]
for repo,rev in models:
 print("downloading",repo,rev,flush=True)
 path=snapshot_download(repo_id=repo,revision=rev)
 print("complete",repo,path,flush=True)
PY
