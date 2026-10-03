"""Download pinned public models without loading any GPU weights."""
from pathlib import Path
import fcntl
import json
import os
import time
import traceback
from huggingface_hub import snapshot_download

root = Path('/home/ubuntu/cross-family-speed-20261002')
root.mkdir(parents=True, exist_ok=True)
lock = (root / 'download.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def write(name, obj):
    tmp = root / (name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(root / name)

models = [
    ('source', 'NousResearch/Meta-Llama-3.1-8B-Instruct', 'd10aef7999a2b5ba950ab3974312feeedbfe0b77'),
    ('target', 'Qwen/Qwen3-14B', '40c069824f4251a91eefaf281ebe4c544efd3e18'),
]
ready = {}
try:
    for name, repo, revision in models:
        write('download-status.json', {'pid': os.getpid(), 'time': time.time(), 'stage': name, 'ready': ready})
        path = snapshot_download(repo, revision=revision, cache_dir=str(root / 'models'),
            allow_patterns=['*.json', '*.safetensors', '*.model', '*.tiktoken', 'merges.txt'], max_workers=4)
        ready[name] = {'repo': repo, 'revision': revision, 'path': path}
    write('models-ready.json', {'time': time.time(), 'models': ready})
    write('download-status.json', {'pid': os.getpid(), 'time': time.time(), 'stage': 'complete', 'ready': ready})
except BaseException:
    write('download-FAILED.json', {'time': time.time(), 'traceback': traceback.format_exc()})
    raise
