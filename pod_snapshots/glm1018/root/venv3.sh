#!/bin/bash
# PyPI CDN stalls on big wheels from this pod -> install the EXACT locked set (hash-checked) from the tsinghua mirror,
# then kv-venv5 = kv-venv + transformers 5.20.1 pins.
source /root/kvenv-glm.sh
for s in venv.sh venv2.sh; do SID=$(ps -eo sid,args | awk -v p="bash /root/$s" 'index($0,p) && !/awk/ {print $1; exit}'); [ -n "$SID" ] && pkill -TERM -s "$SID"; done
sleep 2
cd /opt/kv_cache
uv export --project research/kv-transfer --locked --format requirements-txt --no-emit-project > /root/req.txt 2>/root/logs/export.err || { echo EXPORT_FAIL; cat /root/logs/export.err; exit 1; }
echo "req lines: $(grep -c '==' /root/req.txt)"
[ -x /opt/kv-venv/bin/python ] || uv venv -q /opt/kv-venv --python 3.12
export UV_HTTP_TIMEOUT=120
for i in 1 2 3; do
  uv pip install --python /opt/kv-venv/bin/python --require-hashes -r /root/req.txt \
     --index-url https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match > /root/logs/pip_kv.log 2>&1 && { echo KV_OK; break; }; echo "retry $i"; tail -3 /root/logs/pip_kv.log
done
/opt/kv-venv/bin/python -c "import torch,transformers;print('kv-venv',torch.__version__,transformers.__version__,torch.cuda.device_count())"
rm -rf /opt/kv-venv5 && cp -a /opt/kv-venv /opt/kv-venv5
sed -i 's|/opt/kv-venv\b|/opt/kv-venv5|g' /opt/kv-venv5/bin/activate /opt/kv-venv5/pyvenv.cfg 2>/dev/null
for f in /opt/kv-venv5/bin/*; do [ -f "$f" ] && head -c 2 "$f" | grep -q '#!' && sed -i '1s|/opt/kv-venv/|/opt/kv-venv5/|' "$f"; done
NP=$(/opt/kv-venv/bin/python -c "import numpy;print(numpy.__version__)")
uv pip install --python /opt/kv-venv5/bin/python transformers==5.20.1 huggingface_hub==1.33.0 tokenizers==0.23.3 \
   safetensors==0.8.0 typer httpx numpy==$NP --index-url https://pypi.tuna.tsinghua.edu.cn/simple > /root/logs/venv5.log 2>&1
/opt/kv-venv5/bin/python -c "import torch,transformers,numpy;print('kv-venv5',torch.__version__,transformers.__version__,numpy.__version__)"
echo VENV_FINISHED
