"""Repair optional-library imports in a new CPU-only environment, preserving v1."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/ubuntu/cross-family-long-context-training-20261009')
PINS = ['transformers==4.57.3', 'accelerate==1.14.0', 'huggingface_hub==0.36.0',
        'numpy==1.26.4', 'Pillow==11.3.0', 'scipy==1.15.3', 'scikit-learn==1.7.2', 'jinja2==3.1.6']


def write(path: Path, value: dict) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main() -> None:
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest() == '897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718'
    with (ROOT / 'bootstrap.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = ROOT / 'runtime-setup-v3'
        output.mkdir()
        write(output / 'RESERVED.json', {'started': time.time(), 'pins': PINS,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        try:
            runtime = ROOT / 'runtime-v3'
            assert not runtime.exists()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', USE_TF='0', USE_FLAX='0')
            subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(runtime)], check=True, env=env)
            python = str(runtime / 'bin/python')
            subprocess.run([python, '-m', 'pip', 'install', *PINS], check=True, env=env)
            smoke = '''
import importlib.metadata as m,json,torch
from transformers import AutoTokenizer,LlamaForCausalLM,Qwen2ForCausalLM
from pathlib import Path
root=Path('/home/ubuntu/cross-family-long-context-training-20261009')
snapshots=[root/'models/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77',root/'models/models--Qwen--Qwen2.5-72B-Instruct/snapshots/1793d8dc84ca3da170f80213bdb82b082f9a65c0']
tokenizers=[AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False) for path in snapshots]
tokens=[t.eos_token_id for t in tokenizers]
for t in tokenizers:
 rendered=t.apply_chat_template([{'role':'user','content':'Public runtime template probe.'}],tokenize=False)
 assert isinstance(rendered,str) and len(t.encode(rendered))>0
assert tokens==[128009,151645] and not torch.cuda.is_initialized()
print(json.dumps({'packages':{p:m.version(p) for p in ['torch','transformers','accelerate','huggingface_hub','numpy','Pillow','scipy','scikit-learn','jinja2']},'tokenizer_eos_ids':tokens,'cuda_initialized':False}))
'''
            result = subprocess.run([python, '-c', smoke], env=dict(env, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
                                    check=True, text=True, stdout=subprocess.PIPE)
            write(output / 'DONE.json', {'completed': time.time(), 'validation': json.loads(result.stdout),
                  'v1_and_v2_preserved': True, 'public_models_unchanged': True})
        except BaseException as error:
            write(output / 'FAILED.json', {'failed': time.time(), 'type': type(error).__name__, 'error': str(error)})
            raise


if __name__ == '__main__':
    main()
