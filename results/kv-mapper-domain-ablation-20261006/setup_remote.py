"""Prepare a task-isolated, version-matched environment and public model cache."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/ubuntu/kv-domain-ablation-20261006')
MODELS = {
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3-32B': '9216db5781bf21249d130ec9da846c4624c16137',
}


def record(phase: str, **extra: object) -> None:
    row = {'schema': 'kv-domain.setup.v1', 'phase': phase, 'unix': time.time(),
           'pid': os.getpid(), **extra}
    target = ROOT / 'setup-status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(row, indent=2) + '\n')
    temporary.replace(target)
    print(json.dumps(row), flush=True)


def main() -> None:
    ROOT.mkdir(exist_ok=True)
    python = ROOT / '.venv/bin/python'
    if not python.exists():
        record('create-venv')
        subprocess.run([sys.executable, '-m', 'venv', str(ROOT / '.venv')], check=True, timeout=120)
    record('install-pytorch')
    subprocess.run([str(python), '-m', 'pip', 'install', 'torch==2.9.1',
                    '--index-url', 'https://download.pytorch.org/whl/cu128'], check=True, timeout=1800)
    record('install-runtime')
    subprocess.run([str(python), '-m', 'pip', 'install', 'transformers==4.57.3',
                    'accelerate==1.12.0', 'numpy==1.26.4', 'pytest==8.4.2',
                    'huggingface-hub==0.36.0'], check=True, timeout=900)
    record('download-public-models', models=MODELS)
    download = '''import json
from huggingface_hub import snapshot_download
models = json.loads(__import__('sys').argv[1])
paths = {}
for name, revision in models.items():
    paths[name] = snapshot_download(name, revision=revision,
        allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken'], max_workers=8)
    print(json.dumps({'model': name, 'path': paths[name]}), flush=True)
open('/home/ubuntu/kv-domain-ablation-20261006/model-paths.json', 'w').write(json.dumps(paths, indent=2)+'\\n')
'''
    subprocess.run([str(python), '-c', download, json.dumps(MODELS)], check=True, timeout=7200)
    check = subprocess.check_output([str(python), '-c',
        "import json,torch,transformers,accelerate,numpy;print(json.dumps({'torch':torch.__version__,'transformers':transformers.__version__,'accelerate':accelerate.__version__,'numpy':numpy.__version__,'cuda_devices':torch.cuda.device_count()}))"], text=True)
    record('complete', runtime=json.loads(check))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        record('failed', error=repr(error))
        raise
