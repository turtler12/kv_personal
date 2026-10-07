"""Deploy task-scoped verified runtime files and launch an immutable GPU queue."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REMOTE = '/home/ubuntu/kv-domain-ablation-20261006'
HOSTS = ['68.209.74.213', '68.209.73.165']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ssh(host, code):
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'ubuntu@' + host, 'python3 -c ' + shlex.quote(code)], capture_output=True,
        text=True, check=True, timeout=120)
    return json.loads(result.stdout)

def deploy(host, archive, manifest_path, queue_path):
    queue = json.loads(queue_path.read_text())
    if not queue['id'].replace('-', '').isalnum():
        raise ValueError('unsafe queue id')
    files = [archive, manifest_path, queue_path, HERE / 'remote_supervisor.py']
    subprocess.run(['scp', '-q', *map(str, files), 'ubuntu@' + host + ':' + REMOTE + '/'],
        check=True, timeout=180)
    code = f'''import hashlib,json,pathlib,subprocess,tarfile
root=pathlib.Path({REMOTE!r})
archive=root/{archive.name!r}
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={digest(archive)!r}
manifest=json.loads((root/{manifest_path.name!r}).read_text())
with tarfile.open(archive) as tar:
 for member in tar.getmembers():
  assert member.isfile() and not pathlib.PurePosixPath(member.name).is_absolute() and '..' not in pathlib.PurePosixPath(member.name).parts
 tar.extractall(root/'repo')
for item in manifest['files']:
 assert hashlib.sha256((root/'repo'/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
queue=root/{queue_path.name!r}
assert hashlib.sha256(queue.read_bytes()).hexdigest()=={digest(queue_path)!r}
with (root/{(queue['id']+'-supervisor.log')!r}).open('xb') as log:
 p=subprocess.Popen(['python3',str(root/'remote_supervisor.py'),'--queue',str(queue),'--sha256',{digest(queue_path)!r}],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({{'host':{host!r},'pid':p.pid,'queue_sha256':{digest(queue_path)!r},'runtime_sha256':{digest(archive)!r}}}))
'''
    return ssh(host, code)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', required=True)
    parser.add_argument('--base-manifest', default=str(HERE / 'runtime-v2-manifest.json'))
    parser.add_argument('--include', action='append', default=[])
    parser.add_argument('--queue', action='append', required=True, help='HOST=local-queue-path')
    args = parser.parse_args()
    paths = {item['path'] for item in json.loads(Path(args.base_manifest).read_text())['files']}
    for include in args.include:
        path = REPO / include
        if path.is_dir():
            paths.update(str(p.relative_to(REPO)) for p in path.rglob('*') if p.is_file())
        else:
            paths.add(str(path.relative_to(REPO)))
    manifest = {'schema': 'domain-runtime.v1', 'files': [
        {'path': name, 'bytes': (REPO/name).stat().st_size, 'sha256': digest(REPO/name)}
        for name in sorted(paths)]}
    manifest_path = HERE / (args.version + '-manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    archive = HERE / (args.version + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        for name in sorted(paths):
            tar.add(REPO/name, arcname=name)
    requests = []
    for entry in args.queue:
        host, queue = entry.split('=', 1)
        if host not in HOSTS:
            raise ValueError('host is outside the authorized allocation')
        requests.append((host, archive, manifest_path, Path(queue).resolve()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda request: deploy(*request), requests))
    (HERE / (args.version + '-launches.json')).write_text(json.dumps(receipts, indent=2)+'\n')
    print(json.dumps(receipts))

if __name__ == '__main__':
    main()
