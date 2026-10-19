#!/bin/bash
# restart a stalled uv sync (PyPI CDN stalls), then build /opt/kv-venv5 = kv-venv + transformers 5.x override
source /root/kvenv-glm.sh
SID=$(ps -eo sid,args | awk '/bash \/root\/venv.sh/ && !/awk/ {print $1; exit}')
[ -n "$SID" ] && pkill -TERM -s "$SID"; sleep 2
cd /opt/kv_cache
export UV_HTTP_TIMEOUT=30 UV_CONCURRENT_DOWNLOADS=8
for i in 1 2 3 4 5; do
  date; timeout 900 uv sync --project research/kv-transfer --locked > /root/logs/uv_sync.log 2>&1 && break; echo "retry $i"
done
/opt/kv-venv/bin/python -c "import torch,transformers;print('kv-venv',torch.__version__,transformers.__version__,torch.cuda.device_count())"
# kv-venv5: copy of kv-venv with the GLM-5 transformers pins (numpy etc. kept)
rm -rf /opt/kv-venv5 && cp -a /opt/kv-venv /opt/kv-venv5
sed -i 's#/opt/kv-venv\b#/opt/kv-venv5#g' /opt/kv-venv5/bin/activate /opt/kv-venv5/pyvenv.cfg 2>/dev/null
for f in /opt/kv-venv5/bin/*; do head -c 2 "$f" | grep -q '#!' && sed -i '1s#/opt/kv-venv/#/opt/kv-venv5/#' "$f"; done
uv pip install -q --python /opt/kv-venv5/bin/python transformers==5.20.1 huggingface_hub==1.33.0 tokenizers==0.23.3 \
   safetensors==0.8.0 typer httpx numpy==$(/opt/kv-venv/bin/python -c "import numpy;print(numpy.__version__)") > /root/logs/venv5.log 2>&1
/opt/kv-venv5/bin/python -c "import torch,transformers,numpy;print('kv-venv5',torch.__version__,transformers.__version__,numpy.__version__)"
echo VENV_DONE
