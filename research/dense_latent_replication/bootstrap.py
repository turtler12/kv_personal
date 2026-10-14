"""Install an isolated runtime and pin public checkpoints without acquiring GPUs."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['install', 'models'], default='install')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(args.root / 'cache')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    def status(phase: str, **kwargs: object) -> None:
        value = dict(phase=phase, time=time.time(), pid=os.getpid(), **kwargs)
        write_json(args.root / 'setup-status.json', value)
        print(json.dumps(value), flush=True)

    try:
        if args.stage == 'install':
            runtime = args.root / 'runtime'
            if not (runtime / 'bin/python').exists():
                subprocess.run([sys.executable, '-m', 'venv', str(runtime)], check=True)
            python = str(runtime / 'bin/python')
            status('installing-isolated-runtime')
            subprocess.run([python, '-m', 'pip', 'install', 'torch==2.9.1',
                            '--index-url', 'https://download.pytorch.org/whl/cu128'], check=True)
            subprocess.run([python, '-m', 'pip', 'install', 'transformers==4.57.3',
                            'huggingface-hub==0.36.0', 'datasets==4.4.1',
                            'accelerate==1.12.0', 'numpy==2.2.6', 'pytest==8.4.2',
                            'safetensors==0.7.0', 'sentencepiece==0.2.1',
                            'sympy==1.14.0'], check=True)
            with (args.root / 'requirements-resolved.txt').open('w') as handle:
                subprocess.run([python, '-m', 'pip', 'freeze'], stdout=handle, check=True)
            subprocess.run([python, str(Path(__file__).resolve()), '--root', str(args.root),
                            '--stage', 'models'], check=True)
            return

        from huggingface_hub import HfApi, snapshot_download
        manifest_path = args.root / 'models.json'
        if manifest_path.exists():
            models = json.loads(manifest_path.read_text())
        else:
            api = HfApi()
            models = {f'Qwen/Qwen3-{size}': {'revision': api.model_info(f'Qwen/Qwen3-{size}').sha}
                      for size in ['4B', '8B', '14B']}
            write_json(manifest_path, models)
        for name, record in models.items():
            status('downloading-public-checkpoint', model=name, revision=record['revision'])
            existing = (Path('/dev/shm/onetriangle-qwen-cache/hub') /
                        ('models--' + name.replace('/', '--')) / 'snapshots' / record['revision'])
            if existing.exists() and list(existing.glob('*.safetensors')):
                record['path'] = str(existing)
                record['shared_cache_read_only'] = True
            else:
                record['path'] = snapshot_download(name, revision=record['revision'],
                    allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja'],
                    max_workers=8)
                record['shared_cache_read_only'] = False
            write_json(manifest_path, models)
        status('complete', models=models, versions={name: importlib.metadata.version(name)
            for name in ['torch', 'transformers', 'huggingface-hub', 'datasets', 'numpy']})
    except BaseException as error:
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
