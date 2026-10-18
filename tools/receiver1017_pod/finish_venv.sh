#!/usr/bin/env bash
# finish the venv: kill the stalled uv sync (pid from ps by exact command of our rebuild), sync without the 7 nvidia
# wheels (pypi/fastly stalls on this pod), then install those wheels (sha-verified, from pypi.nvidia.com) with --no-deps
for p in $(ps -eo pid,args | awk '$2=="uv" && $3=="sync" {print $1}'); do kill -TERM $p; done
for p in $(ps -eo pid,args | awk '$2=="bash" && $3=="/root/rebuild_venv.sh" {print $1}'); do kill -TERM $p; done
sleep 3
rm -rf /root/uv-cache/.tmp*
cd /opt/kv_cache
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=60
NP=""
for n in nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12; do NP="$NP --no-install-package $n"; done
uv sync --project research/kv-transfer --locked $NP 2>&1 | tail -5
echo "SYNC_RC=${PIPESTATUS[0]}"
uv pip install --python /opt/kv-venv/bin/python --no-deps /root/wheels/*.whl 2>&1 | tail -5
echo "PIP_RC=${PIPESTATUS[0]}"
/opt/kv-venv/bin/python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), torch.cuda.get_device_name(0)); import torch.nn.functional as F; x=torch.randn(64,64,device='cuda'); print('matmul ok', (x@x).sum().item()!=0)"
