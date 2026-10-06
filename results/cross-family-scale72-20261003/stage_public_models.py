"""Stage pinned public model artifacts; never initialize CUDA or run inference."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from huggingface_hub import HfApi, snapshot_download

ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
MODELS = (
    ('source', 'NousResearch/Meta-Llama-3.1-8B-Instruct',
     'd10aef7999a2b5ba950ab3974312feeedbfe0b77'),
    ('target', 'Qwen/Qwen2.5-72B-Instruct',
     '1793d8dc84ca3da170f80213bdb82b082f9a65c0'),
)


def write(name, value):
    path = ROOT / name
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    records = {}
    try:
        for name, repo, revision in MODELS:
            write('staging-status.json', {'stage': 'download', 'model': name,
                  'repository': repo, 'revision': revision, 'time': time.time(),
                  'pid': os.getpid(), 'completed': records})
            info = HfApi().model_info(repo, revision=revision)
            if info.sha != revision:
                raise RuntimeError(f'revision mismatch for {repo}: {info.sha}')
            path = Path(snapshot_download(repo, revision=revision,
                        cache_dir=str(ROOT / 'models'),
                        allow_patterns=['*.json', '*.safetensors', '*.model',
                                        'tokenizer*', 'merges.txt', 'vocab*'],
                        max_workers=4))
            config = json.loads((path / 'config.json').read_text())
            expected = ('llama', 32) if name == 'source' else ('qwen2', 80)
            if (config['model_type'], config['num_hidden_layers']) != expected:
                raise RuntimeError('model geometry differs from the pinned pair')
            records[name] = {'repository': repo, 'revision': revision,
                             'path': str(path), 'files': []}
            write('staging-status.json', {'stage': 'hash', 'model': name,
                  'time': time.time(), 'pid': os.getpid(), 'completed': records})
            for file in sorted(path.iterdir()):
                if not file.is_file():
                    continue
                digest = hashlib.sha256()
                with file.open('rb') as stream:
                    for block in iter(lambda: stream.read(16 * 1024**2), b''):
                        digest.update(block)
                records[name]['files'].append({'file': file.name,
                    'bytes': file.stat().st_size, 'sha256': digest.hexdigest()})
            write('public-model-manifest.json', records)
        write('staging-DONE.json', {'time': time.time(), 'models': records})
        write('staging-status.json', {'stage': 'complete', 'time': time.time(),
              'pid': os.getpid(), 'completed': records})
    except BaseException as exc:
        write('staging-FAILED.json', {'time': time.time(), 'error': repr(exc),
              'traceback': traceback.format_exc(), 'completed': records})
        raise


if __name__ == '__main__':
    main()
