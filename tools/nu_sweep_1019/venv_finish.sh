for p in $(ps -eo pid,args | awk "\$2==\"uv\" && \$3==\"sync\" {print \$1}"); do kill -TERM $p; done
for p in $(ps -eo pid,args | awk "\$2==\"bash\" && \$3==\"/root/nu/fixvenv.sh\" {print \$1}"); do kill -TERM $p; done
sleep 3; rm -rf /root/uv-cache/.tmp*
cd /opt/kv_cache
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=60
NP=""
for n in nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12 nvidia-cuda-nvrtc-cu12 nvidia-curand-cu12 nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12 pyarrow torch triton; do NP="$NP --no-install-package $n"; done
uv sync --project research/kv-transfer --locked $NP 2>&1 | tail -5; echo "SYNC_RC=${PIPESTATUS[0]}"
uv pip install --python /opt/kv-venv/bin/python --no-deps /root/wheels/*.whl 2>&1 | tail -5; echo "PIP_RC=${PIPESTATUS[0]}"
/opt/kv-venv/bin/python -c "import torch, pyarrow, transformers; print(\"torch\", torch.__version__, torch.cuda.get_device_name(0)); x=torch.randn(64,64,device=\"cuda\"); print(\"matmul ok\", (x@x).sum().item()!=0)"
rm -rf /root/uv-cache
grep -q "matmul ok True" /root/nu/logs/fetch3.log && bash /opt/kv_cache/tools/nu_sweep_1019/setup.sh > /root/nu/logs/setup.log 2>&1
