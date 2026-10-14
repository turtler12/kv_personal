#!/usr/bin/env python3
"""Prepare an isolated runtime and pinned PUBLIC model snapshots; never run CUDA."""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/home/ubuntu/cross-family-long-context-training-20261009')
MODELS = {
    'source': {'repo_id': 'NousResearch/Meta-Llama-3.1-8B-Instruct',
               'revision': 'd10aef7999a2b5ba950ab3974312feeedbfe0b77'},
    'target': {'repo_id': 'Qwen/Qwen2.5-72B-Instruct',
               'revision': '1793d8dc84ca3da170f80213bdb82b082f9a65c0'},
}


def write_new(path: Path, value: dict) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def event(name: str, **values: object) -> None:
    print(json.dumps({'event': name, 'time': time.time(), **values}), flush=True)


def run(command: list[str]) -> None:
    event('command_started', command=command)
    subprocess.run(command, check=True)
    event('command_completed', command=command)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'bootstrap.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = ROOT / 'setup-v1'
        stage.mkdir(exist_ok=False)
        write_new(stage / 'RESERVED.json', {'started': time.time(), 'public_models_only': True,
                  'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        try:
            runtime = ROOT / 'runtime-v1'
            run([sys.executable, '-m', 'venv', '--system-site-packages', str(runtime)])
            python = str(runtime / 'bin/python')
            run([python, '-m', 'pip', 'install', 'transformers==4.57.3',
                 'accelerate==1.14.0', 'huggingface_hub==0.36.0', 'numpy==1.26.4'])
            downloader = '''
import hashlib, importlib.metadata, json, os, pathlib, time
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from huggingface_hub import snapshot_download
root = pathlib.Path(ROOT_TEXT)
models = MODELS_LITERAL
result = {}
for name, spec in models.items():
    print(json.dumps({'event':'public_snapshot_started','model':name,'time':time.time()}), flush=True)
    path = pathlib.Path(snapshot_download(repo_id=spec['repo_id'], revision=spec['revision'],
        cache_dir=str(root/'models'), token=False, max_workers=8,
        allow_patterns=['*.json','*.safetensors','*.model','merges.txt','vocab.*','tokenizer.*','special_tokens_map.json']))
    files = {}
    for item in sorted(path.rglob('*')):
        if item.is_file():
            digest = hashlib.sha256()
            with item.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8*1024*1024), b''):
                    digest.update(chunk)
            files[str(item.relative_to(path))] = {'bytes':item.stat().st_size,'sha256':digest.hexdigest()}
    result[name] = {**spec, 'path':str(path), 'files':files}
    print(json.dumps({'event':'public_snapshot_complete','model':name,'files':len(files),'time':time.time()}), flush=True)
receipt = {'models':result,'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','accelerate','huggingface_hub','numpy']},'completed':time.time(),'public_models_only':True}
with (root/'setup-v1/public-model-manifest.json').open('x') as stream:
    json.dump(receipt, stream, indent=2, sort_keys=True)
    stream.write('\\n')
'''.replace('ROOT_TEXT', repr(str(ROOT))).replace('MODELS_LITERAL', repr(MODELS))
            run([python, '-c', downloader])
            manifest = stage / 'public-model-manifest.json'
            write_new(stage / 'DONE.json', {'completed': time.time(),
                      'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                      'gpu_job_started': False, 'private_checkpoint_transferred': False})
            event('setup_complete')
        except BaseException as exc:
            write_new(stage / 'FAILED.json', {'failed': time.time(), 'type': type(exc).__name__,
                      'error': str(exc)})
            traceback.print_exc()
            raise


if __name__ == '__main__':
    main()
