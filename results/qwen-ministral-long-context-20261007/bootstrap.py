"""Prepare an isolated public-model runtime without using any GPUs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/home/ubuntu/qwen-ministral-long-context-20261007')
TARGET = 'mistralai/Ministral-3-14B-Instruct-2512-BF16'
REVISION = '62fe147ff09274aafff903249ac86f3e6c827a85'


def record(**fields):
    path = ROOT / 'bootstrap.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'time': time.time(), 'pid': os.getpid(), **fields}, indent=2))
    temporary.replace(path)


def main():
    if Path.cwd() != ROOT or ROOT.resolve() != ROOT:
        raise RuntimeError('bootstrap requires the dedicated campaign directory')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    record(status='running', stage='environment')
    runtime = ROOT / 'runtime'
    if not (runtime / 'bin/python').exists():
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(runtime)], check=True)
    python = str(runtime / 'bin/python')
    # Public packages only, isolated from the runtime used by existing jobs.
    subprocess.run([python, '-m', 'pip', 'install', '--disable-pip-version-check',
                    'transformers==5.0.0', 'mistral-common[image]==1.8.8',
                    'accelerate==1.12.0', 'datasets==4.4.1', 'pytest==9.0.2',
                    'numpy==1.26.4', 'opencv-python-headless==4.11.0.86',
                    'jinja2==3.1.6', 'scipy==1.13.1'], check=True)
    record(status='running', stage='public-model-download')
    code = """
import json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
root=Path(sys.argv[1])
path=snapshot_download(repo_id=sys.argv[2],revision=sys.argv[3],cache_dir=str(root/'models'),
 allow_patterns=['*.json','*.safetensors','*.model','*.tiktoken','*.jinja','tekken.json'])
(root/'target-path.json').write_text(json.dumps({'path':path,'model':sys.argv[2],'revision':sys.argv[3]},indent=2))
import torch,transformers,mistral_common,tokenizers,huggingface_hub
(root/'runtime-versions.json').write_text(json.dumps({'torch':torch.__version__,
 'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,
 'huggingface_hub':huggingface_hub.__version__,'cuda':torch.version.cuda},indent=2))
"""
    subprocess.run([python, '-c', code, str(ROOT), TARGET, REVISION], check=True)
    record(status='complete', stage='complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        record(status='failed', error=traceback.format_exc())
        raise
