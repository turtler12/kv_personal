#!/bin/bash
# side venv for the OpenRouter tools (tools/or_native.py): CPU torch + transformers 5.x tokenizer stack + datasets.
# Independent of /opt/kv-venv(5) (being built by the coordinator); its own uv cache, deleted afterwards.
set -u
export UV_CACHE_DIR=/root/uv-cache-or UV_HTTP_TIMEOUT=60 UV_CONCURRENT_DOWNLOADS=4
date
uv venv -q --python 3.12 /opt/or-venv
for i in 1 2 3 4; do
  timeout 900 uv pip install -q --python /opt/or-venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu" transformers==5.20.1 \
    huggingface_hub==1.33.0 tokenizers==0.23.3 safetensors==0.8.0 datasets==4.4.1 numpy==2.3.5 pyarrow==25.0.0 \
    pandas typer httpx accelerate==1.12.0 scipy sentencepiece protobuf jinja2 && break
  echo "retry $i"
done
/opt/or-venv/bin/python -c "import torch,transformers,datasets,tokenizers;print('or-venv',torch.__version__,transformers.__version__,datasets.__version__)"
rm -rf /root/uv-cache-or
date; echo OR_VENV_DONE
