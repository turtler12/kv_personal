"""Prepare an isolated runtime and pinned public weights on an existing GPU node.

Does not allocate a GPU, start training, or change another environment.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--lane', choices=['kvlingo', 'heterofold'], required=True)
    parser.add_argument('--stage', choices=['install', 'download'], default='install')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    def status(phase, **fields):
        row = {'phase': phase, 'lane': args.lane, 'time': time.time(),
               'pid': os.getpid(), **fields}
        write_json(args.root / 'setup-status.json', row)
        print(json.dumps(row), flush=True)

    try:
        if args.stage == 'install':
            environment = args.root / 'runtime'
            if not (environment / 'bin/python').exists():
                status('creating-environment')
                subprocess.run([sys.executable, '-m', 'venv', str(environment)], check=True)
            python = str(environment / 'bin/python')
            status('installing-torch')
            subprocess.run([python, '-m', 'pip', 'install', 'torch==2.9.1',
                            '--index-url', 'https://download.pytorch.org/whl/cu128'], check=True)
            packages = ['accelerate==1.12.0', 'numpy==1.26.4', 'datasets==4.4.1',
                        'pytest==8.4.2', 'sentencepiece==0.2.1']
            if args.lane == 'kvlingo':
                packages += ['transformers==4.57.3', 'huggingface-hub==0.36.0']
            else:
                packages += ['transformers==5.0.0', 'mistral-common[image]>=1.8.8,<2.0']
            status('installing-libraries')
            subprocess.run([python, '-m', 'pip', 'install', *packages], check=True)
            with (args.root / 'requirements-resolved.txt').open('w') as handle:
                subprocess.run([python, '-m', 'pip', 'freeze'], stdout=handle, check=True)
            subprocess.run([python, str(Path(__file__).resolve()), '--root', str(args.root),
                            '--lane', args.lane, '--stage', 'download'], check=True)
            return

        from huggingface_hub import HfApi, snapshot_download
        api = HfApi()
        models = ({'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
                   'Qwen/Qwen3-1.7B': None} if args.lane == 'kvlingo' else
                  {'Qwen/Qwen3-4B': '1cfa9a7208912126459214e8b04321603b3df60c',
                   'mistralai/Ministral-3-14B-Instruct-2512-BF16':
                   '62fe147ff09274aafff903249ac86f3e6c827a85'})
        manifest = args.root / 'models.json'
        if manifest.exists():
            records = json.loads(manifest.read_text())
        else:
            records = {name: {'revision': revision or api.model_info(name).sha}
                       for name, revision in models.items()}
            write_json(manifest, records)
        for name, record in records.items():
            status('downloading-public-model', model=name, revision=record['revision'])
            record['path'] = snapshot_download(
                name, revision=record['revision'], max_workers=8,
                allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt',
                                '*.tiktoken', '*.jinja', 'tekken.json'],
            )
            write_json(manifest, records)
        versions = {name: importlib.metadata.version(name)
                    for name in ['torch', 'transformers', 'huggingface-hub', 'datasets']}
        status('complete', versions=versions, models=records)
    except Exception as error:
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
