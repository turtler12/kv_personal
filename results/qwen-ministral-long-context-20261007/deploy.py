"""Upload an immutable, allowlisted campaign source snapshot and queue it."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

HOST = 'ubuntu@209.20.157.40'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
FILES = ('PLAN.md', 'UPSTREAM.md', 'modeling.py', 'test_modeling.py', 'data.py',
         'test_data.py', 'tokenization.py', 'test_tokenization.py', 'chat_protocol.py',
         'test_chat_protocol.py', 'experiment.py', 'preflight.py', 'supervise.py',
         'natural_data.py', 'test_natural_data.py', 'run_stage.py', 'test_run_stage.py')
NATURAL_FILES = ('prepare_natural.py', 'natural_data.py', 'test_natural_data.py')
CODE_FILES = ('experiment.py', 'modeling.py', 'tokenization.py', 'chat_protocol.py',
              'data.py', 'natural_data.py', 'run_stage.py')
REMOTE = r'''
import hashlib,io,json,os,pathlib,subprocess,sys,tarfile,time
root=pathlib.Path(sys.argv[1]);version=sys.argv[2];kind=sys.argv[3]
directory=root/version
directory.mkdir(exist_ok=False)
archive=tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz')
hashes={}
for member in archive.getmembers():
    if not member.isfile() or pathlib.PurePosixPath(member.name).name != member.name:
        raise RuntimeError('unsafe source archive entry')
    content=archive.extractfile(member).read()
    (directory/member.name).write_bytes(content)
    hashes[member.name]=hashlib.sha256(content).hexdigest()
manifest={'version':version,'files':hashes,'installed_at':time.time()}
(directory/'deployment.json').write_text(json.dumps(manifest,indent=2))
if kind=='code-only':
    receipt=dict(manifest,kind=kind,supervisor_pid=None)
    (root/(version+'-launch.json')).write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))
    sys.exit(0)
if kind=='natural':
    command=[str(root/'runtime/bin/python'),'-u',str(directory/'prepare_natural.py'),
             '--root',str(root),'--output',str(root/version.replace('data-src','natural-data'))]
else:
    command=['/usr/bin/python3','-u',str(directory/'supervise.py'),
             '--root',str(root),'--version',version]
with (root/(version+'-supervisor.log')).open('x') as log:
    child=subprocess.Popen(command,cwd=root,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,start_new_session=True)
receipt=dict(manifest,supervisor_pid=child.pid,kind=kind,command=command)
(root/(version+'-launch.json')).write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', required=True)
    parser.add_argument('--kind', choices=('experiment', 'natural', 'code-only'), default='experiment')
    args = parser.parse_args()
    pattern = r'data-src-v\d{3}' if args.kind == 'natural' else r'src-v\d{3}'
    if not re.fullmatch(pattern, args.version):
        raise ValueError('version does not match the deployment kind')
    here = Path(__file__).resolve().parent
    receipt = here / f'{args.version}-deployment.json'
    if receipt.exists():
        raise RuntimeError('this local source version was already deployed')
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        selected = (NATURAL_FILES if args.kind == 'natural' else
                    CODE_FILES if args.kind == 'code-only' else FILES)
        for filename in selected:
            if (here / filename).is_symlink():
                raise RuntimeError('source payload cannot contain symlinks')
            archive.add(here / filename, arcname=filename, recursive=False)
    # The command contains only static source and validated path/version values.
    import shlex
    command = ' '.join(shlex.quote(x) for x in ['/usr/bin/python3', '-c', REMOTE, ROOT, args.version, args.kind])
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, command],
                            input=stream.getvalue(), capture_output=True, check=True)
    value = json.loads(result.stdout)
    for filename, expected in value['files'].items():
        if hashlib.sha256((here / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'deployed hash mismatch: {filename}')
    receipt.write_text(json.dumps(value, indent=2))
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
