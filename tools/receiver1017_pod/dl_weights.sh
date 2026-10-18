#!/usr/bin/env bash
# weights -> /dev/shm/hf-hub at the pinned revisions (kvt/registry.py), independent of the kvt venv
set -euo pipefail
export HF_HUB_CACHE=/dev/shm/hf-hub
mkdir -p $HF_HUB_CACHE
[ -x /root/hfdl/bin/python ] || { uv venv -q /root/hfdl --python 3.12; UV_CACHE_DIR=/root/uv-cache-hf uv pip install -q --python /root/hfdl/bin/python huggingface_hub hf_transfer; }
export HF_HUB_ENABLE_HF_TRANSFER=1
for spec in "Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e" "Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c" \
            "Qwen/Qwen3-14B 40c069824f4251a91eefaf281ebe4c544efd3e18" "Qwen/Qwen3-32B 9216db5781bf21249d130ec9da846c4624c16137"; do
  set -- $spec
  /root/hfdl/bin/python -c "
import sys; from huggingface_hub import snapshot_download
print(sys.argv[1], snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=['*.json','*.safetensors','*.txt']), flush=True)" $1 $2 &
done
wait
echo DL_DONE
