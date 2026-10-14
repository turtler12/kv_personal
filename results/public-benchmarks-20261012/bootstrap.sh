#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/home/ubuntu/kv-public-benchmarks-20261012
python3 -m venv --system-site-packages "$root/runtime"
"$root/runtime/bin/python" -m pip install 'transformers==4.57.3' 'accelerate==1.14.0' 'huggingface_hub==0.36.2' 'safetensors==0.8.0' 'numpy==1.24.4' 'jinja2==3.1.6' 'pillow==11.3.0'
"$root/runtime/bin/python" -c 'import torch,transformers; print(torch.__version__,transformers.__version__); assert torch.cuda.device_count()==4'
"$root/runtime/bin/python" "$root/bootstrap.py"
