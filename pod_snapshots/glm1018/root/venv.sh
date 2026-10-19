#!/bin/bash
source /root/kvenv-glm.sh
cd /opt/kv_cache
date; timeout 3600 uv sync --project research/kv-transfer --locked > /root/logs/uv_sync.log 2>&1; echo "uv exit $?"; date
/opt/kv-venv/bin/python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.device_count())"
rm -rf $UV_CACHE_DIR
