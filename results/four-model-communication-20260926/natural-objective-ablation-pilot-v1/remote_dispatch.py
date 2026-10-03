"""Upload the approved small payload, verify every byte, and launch once."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
DEST = '/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1'
REMOTE = 'ubuntu@192.222.58.253'
PYTHON = '/home/ubuntu/model-mesh-20260926/runtime/bin/python'
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2']


def ssh(code):
    result = subprocess.run(['ssh', *OPTS, REMOTE, 'python3 -c ' + shlex.quote(code)],
                            check=True, capture_output=True, text=True, timeout=180)
    return result.stdout


def record(name, value):
    with (ROOT / name).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['upload', 'launch'])
    args = parser.parse_args()
    manifest_bytes = (ROOT / 'upload-manifest-v1.json').read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == '8cefe0b33f73fced44213f3f91bbfc5bad8ea54cb80c56ca64855d6b56a4cd44'
    inventory = json.loads(manifest_bytes)['files']
    count = len(inventory)
    assert count == 21 and len({Path(row['path']).name for row in inventory}) == count
    for row in inventory:
        local = ROOT / 'upload-v1' / Path(row['path']).name
        assert local.stat().st_size == row['bytes']
        assert hashlib.sha256(local.read_bytes()).hexdigest() == row['sha256']
    protocol = ROOT / 'protocol-gh200-v1.json'
    digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert digest == '42825802ad9bf54b7319ec4c20f4f7f478a624997f15ecabbf2201e669760a48'
    if args.action == 'upload':
        archive = ROOT / 'code-config-data-v1.tar.gz'
        archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        assert archive_sha == '6fe28a4e49089c0424b2104f5f4e41a0566d6582ac913ab5a0b86bb20b7320d0'
        ssh(f"import pathlib; p=pathlib.Path({DEST!r}); p.mkdir(exist_ok=False)")
        subprocess.run(['scp', *OPTS, str(archive), REMOTE + ':' + DEST + '/' + archive.name], check=True, timeout=180)
        install = f'''import hashlib,json,pathlib,tarfile
root=pathlib.Path({DEST!r})
archive=root/'code-config-data-v1.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={archive_sha!r}
code=root/'code-v1'
code.mkdir(exist_ok=False)
with tarfile.open(archive,'r:gz') as tar:
 members=tar.getmembers()
 assert len(members)=={count} and all(m.isfile() and '/' not in m.name and m.name not in ('.','..') for m in members)
 assert len(set(m.name for m in members))=={count}
 for member in members:
  with (code/member.name).open('xb') as stream: stream.write(tar.extractfile(member).read())
(root/'attempt-v1'/'gh200').mkdir(parents=True,exist_ok=False)
print(json.dumps({{'bundle_sha256':{archive_sha!r},'files':len(members)}}))
'''
        installed = json.loads(ssh(install))
    else:
        installed = None
    command = [PYTHON, DEST + '/code-v1/' + ('pilot_driver.py' if args.action == 'upload' else 'transfer_launch.py'),
               '--protocol', DEST + '/code-v1/protocol-gh200-v1.json', '--protocol-sha256', digest]
    if args.action == 'upload':
        command.append('--validate-only')
    entrypoint = f'''import hashlib,json,os,pathlib
records=json.loads({json.dumps(inventory)!r})
assert len(records)=={count}
for row in records:
 p=pathlib.Path(row['path'])
 assert p.parent==pathlib.Path({(DEST + '/code-v1')!r}) and p.is_file() and not p.is_symlink()
 assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],str(p)
command={command!r}
os.execv(command[0],command)
'''
    with (ROOT / f'remote-entrypoint-{args.action}-v1.py').open('x') as stream:
        stream.write(entrypoint)
    response = json.loads(ssh(entrypoint))
    receipt = {'unix': time.time(), 'action': args.action, 'host': REMOTE, 'protocol_sha256': digest,
               'full_payload_preimport_verified': True, 'no_tensors_uploaded': True,
               'entrypoint_sha256': hashlib.sha256(entrypoint.encode()).hexdigest(),
               'installation': installed, 'response': response}
    record(f'{args.action}-receipt-gh200-v1.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
