#!/bin/bash
# exact locked set, hash-checked, --no-deps: everything but torch from the tsinghua mirror (PyPI files),
# torch==2.9.1+cu128 from the PyTorch index; then kv-venv5 (transformers 5.20.1 pins + kernels).
source /root/kvenv-glm.sh
cd /opt/kv_cache
python3 - <<'PY'
import re
txt=open('/root/req.txt').read()
blocks=re.split(r'\n(?=[A-Za-z0-9_.\-]+(?:\[[^\]]*\])?==)', txt)
t=[b for b in blocks if b.startswith('torch==2.9.1+cu128')]
o=[b for b in blocks if not b.startswith('torch==')]
open('/root/req_torch.txt','w').write('\n'.join(t)+'\n'); open('/root/req_notorch.txt','w').write('\n'.join(o)+'\n')
print('torch blocks',len(t),'other',len(o))
PY
export UV_HTTP_TIMEOUT=120
uv pip install --python /opt/kv-venv/bin/python --no-deps --require-hashes -r /root/req_notorch.txt \
   --index-url https://pypi.tuna.tsinghua.edu.cn/simple > /root/logs/pip_kv.log 2>&1 && echo DEPS_OK || tail -5 /root/logs/pip_kv.log
uv pip install --python /opt/kv-venv/bin/python --no-deps --require-hashes -r /root/req_torch.txt \
   --index-url https://download.pytorch.org/whl/cu128 > /root/logs/pip_torch.log 2>&1 && echo TORCH_OK || tail -5 /root/logs/pip_torch.log
/opt/kv-venv/bin/python -c "import torch,transformers;print('kv-venv',torch.__version__,transformers.__version__,torch.cuda.device_count())"
rm -rf /opt/kv-venv5 && cp -a /opt/kv-venv /opt/kv-venv5
sed -i 's|/opt/kv-venv\b|/opt/kv-venv5|g' /opt/kv-venv5/bin/activate /opt/kv-venv5/pyvenv.cfg 2>/dev/null
for f in /opt/kv-venv5/bin/*; do [ -f "$f" ] && head -c 2 "$f" | grep -q '#!' && sed -i '1s|/opt/kv-venv/|/opt/kv-venv5/|' "$f"; done
NP=$(/opt/kv-venv/bin/python -c "import numpy;print(numpy.__version__)")
uv pip install --python /opt/kv-venv5/bin/python transformers==5.20.1 huggingface_hub==1.33.0 tokenizers==0.23.3 \
   safetensors==0.8.0 'kernels>=0.17.2,<0.18' typer httpx numpy==$NP torch==2.9.1+cu128 \
   --index-url https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://download.pytorch.org/whl/cu128 \
   > /root/logs/venv5.log 2>&1 || tail -5 /root/logs/venv5.log
/opt/kv-venv5/bin/python -c "import torch,transformers,numpy,kernels;print('kv-venv5',torch.__version__,transformers.__version__,numpy.__version__,kernels.__version__)"
echo VENV_FINISHED
