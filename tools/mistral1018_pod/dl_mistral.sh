#!/usr/bin/env bash
# Mistral weights -> /dev/shm/hf-hub at the registry pins, 2 streams total (one snapshot at a time, max_workers=2)
set -euo pipefail
export HF_HUB_CACHE=/dev/shm/hf-hub HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p $HF_HUB_CACHE
[ -x /root/hfdl/bin/python ] || { uv venv -q /root/hfdl --python 3.12; UV_CACHE_DIR=/root/uv-cache-hf uv pip install -q --python /root/hfdl/bin/python huggingface_hub; rm -rf /root/uv-cache-hf; }
for spec in "mistralai/Ministral-3-3B-Instruct-2512-BF16 b6d637bef2393152b3da2b2fde72eecdee30557e" \
            "mistralai/Mistral-Medium-3.5-128B 22b2b868a15677cfa6061277ed2f653d1349a9ab"; do
  set -- $spec
  for try in 1 2 3 4 5; do
    /root/hfdl/bin/python -c "
import sys; from huggingface_hub import snapshot_download
print(sys.argv[1], snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=2,
      allow_patterns=['*.json','*.jinja','tokenizer*','model-*.safetensors','model.safetensors']), flush=True)" $1 $2 && break
    echo "retry $try $1"; sleep 30
  done
done
du -sh $HF_HUB_CACHE/models--mistralai--*; df -h /dev/shm | tail -1
echo DL_DONE
