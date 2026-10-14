"""Install the exact source64-v001 archive approved by the user; no GPU launch."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HOST = 'ubuntu@209.20.157.40'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
SHA256 = 'ad0833601b0f602dc5478fddab89683e808d66696cab6cfd317dc2acaa0b71ae'
REMOTE = r'''
import hashlib, io, json, pathlib, sys, tarfile, time
root = pathlib.Path(sys.argv[1])
expected = sys.argv[2]
host = sys.argv[3]
blob = sys.stdin.buffer.read()
assert hashlib.sha256(blob).hexdigest() == expected, 'archive hash mismatch'
if host == 'ubuntu@68.209.73.165':
    runtime = pathlib.Path('/home/ubuntu/kv-paper-replication-20261008/runtime')
    model = pathlib.Path('/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')
    assert (runtime / 'bin/python').is_file() and (model / 'config.json').is_file()
    root.mkdir(exist_ok=False)
    (root / 'runtime').symlink_to(runtime, target_is_directory=True)
    alias = pathlib.Path('/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')
    alias.parent.mkdir(parents=True, exist_ok=True)
    if alias.exists() or alias.is_symlink():
        assert alias.resolve() == model.resolve(), 'existing public model alias differs'
    else:
        alias.symlink_to(model, target_is_directory=True)
    with (root / 'bootstrap.json').open('x') as stream:
        json.dump(dict(status='complete', time=time.time(), runtime_reused=str(runtime),
                       public_model=str(model), public_model_alias=str(alias)), stream, indent=2)
assert root.is_dir() and not root.is_symlink(), 'unsafe campaign root'
directory = root / 'source64-v001'
assert not directory.exists() and not directory.is_symlink(), 'source version already exists'
names = {'source64_feasibility.py', 'source64_queue.py', 'modeling.py', 'data.py',
         'chat_protocol.py', 'tokenization.py', 'test_source64_feasibility.py',
         'test_source64_queue.py', 'deployment.json'}
with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as archive:
    entries = archive.getmembers()
    assert len(entries) == len(names) and {m.name for m in entries} == names
    assert all(m.isfile() and pathlib.PurePosixPath(m.name).name == m.name for m in entries)
    contents = {m.name: archive.extractfile(m).read() for m in entries}
manifest = json.loads(contents['deployment.json'])
assert set(manifest['files']) == names - {'deployment.json'}
assert manifest['destination_directory'] == str(directory)
for name, expected_hash in manifest['files'].items():
    assert hashlib.sha256(contents[name]).hexdigest() == expected_hash, name
directory.mkdir(exist_ok=False)
for name, data in contents.items():
    with (directory / name).open('xb') as stream:
        stream.write(data)
for name, expected_hash in manifest['files'].items():
    assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected_hash, name
receipt = dict(installed_at=time.time(), host=host,
               version='source64-v001', directory=str(directory), archive_sha256=expected,
               files=manifest['files'], uploaded=True, supervisor_pid=None,
               authorization='User approved the exact bundle and run, then directed use of other available H100s.' if host != 'ubuntu@209.20.157.40' else 'User explicitly approved this exact bundle, destination and run.')
with (root / 'source64-v001-deployment-receipt.json').open('x') as stream:
    json.dump(receipt, stream, indent=2)
print(json.dumps(receipt))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=(HOST, 'ubuntu@68.209.73.165'), default=HOST)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    receipt_name = 'source64-v001-deployment-receipt.json' if args.host == HOST else 'source64-v001-lily-deployment-receipt.json'
    receipt_path = here / receipt_name
    if receipt_path.exists():
        raise RuntimeError('local deployment receipt already exists; inspect before any retry')
    blob = (here / 'deployment-bundles/source64-v001.tar.gz').read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise RuntimeError('approved source archive changed')
    remote_command = shlex.join(['/usr/bin/python3', '-c', REMOTE, ROOT, SHA256, args.host])
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
         '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', args.host, remote_command],
        input=blob, capture_output=True, check=True, timeout=90)
    receipt = json.loads(result.stdout)
    if receipt['archive_sha256'] != SHA256 or not receipt['uploaded']:
        raise RuntimeError('invalid remote deployment receipt')
    with receipt_path.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
