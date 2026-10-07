"""Collect bounded task evidence without downloading model/checkpoint tensors."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

HERE = Path(__file__).resolve().parent
HOSTS = {'experiments': '68.209.74.213', 'lily': '68.209.73.165'}
CODE = r'''import io,pathlib,sys,tarfile
root=pathlib.Path('/home/ubuntu/kv-domain-ablation-20261006')
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as tar:
 for subdir in ('jobs','runs','qa-dev-v1'):
  for p in sorted((root/subdir).rglob('*')):
   if p.is_file() and p.suffix in ('.json','.jsonl','.log') and p.stat().st_size<20000000:
    tar.add(p,arcname=str(p.relative_to(root)))
sys.stdout.buffer.write(buf.getvalue())
'''

def collect(item):
    name, host = item
    completed = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'ubuntu@'+host, 'python3 -c '+shlex.quote(CODE)], capture_output=True,
        check=True, timeout=90)
    out = HERE / 'collected' / name
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(completed.stdout), mode='r:gz') as tar:
        for member in tar.getmembers():
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError('unsafe archive member')
        tar.extractall(out)
    receipt = {'host': host, 'collected_unix': time.time(), 'bytes': len(completed.stdout)}
    (out / 'collection.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        print(json.dumps(list(pool.map(collect, HOSTS.items()))))
