"""Install the reviewable seven-file transfer bundle after explicit host approval."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HOST = 'ubuntu@68.209.73.165'
ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
SHA256 = '80aeda8d86608575ee0b9645b6d0fa6678dc47bea2eb16471c26b4c74fe4811a'
REMOTE = r'''
import hashlib,io,json,pathlib,sys,tarfile,time
root=pathlib.Path(sys.argv[1])
expected=sys.argv[2]
assert root.is_dir() and not root.is_symlink()
assert (root/'runtime/bin/python').is_file()
directory=root/'src-v004'
receipt_path=root/'src-v004-lily-deployment-receipt.json'
assert not directory.exists() and not directory.is_symlink()
assert not receipt_path.exists()
blob=sys.stdin.buffer.read()
assert hashlib.sha256(blob).hexdigest()==expected
allowed={'experiment.py','modeling.py','tokenization.py','chat_protocol.py',
         'data.py','natural_data.py','run_stage.py','deployment.json'}
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as archive:
    members=archive.getmembers()
    assert len(members)==len(allowed) and {m.name for m in members}==allowed
    assert all(m.isfile() and pathlib.PurePosixPath(m.name).name==m.name for m in members)
    contents={m.name:archive.extractfile(m).read() for m in members}
manifest=json.loads(contents['deployment.json'])
assert manifest['version']=='src-v004'
assert manifest['destination_host']=='ubuntu@68.209.73.165'
assert manifest['destination_directory']==str(directory)
assert set(manifest['files'])==allowed-{'deployment.json'}
for name,digest in manifest['files'].items():
    assert hashlib.sha256(contents[name]).hexdigest()==digest,name
directory.mkdir()
for name,data in contents.items():
    with (directory/name).open('xb') as stream: stream.write(data)
for name,digest in manifest['files'].items():
    assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==digest,name
receipt=dict(host='ubuntu@68.209.73.165',directory=str(directory),installed_at=time.time(),
             archive_sha256=expected,files=manifest['files'],uploaded=True,gpu_job_launched=False)
with receipt_path.open('x') as stream: json.dump(receipt,stream,indent=2)
print(json.dumps(receipt))
'''


def main():
    here = Path(__file__).resolve().parent
    receipt = here / 'src-v004-lily-deployment-receipt.json'
    if receipt.exists():
        raise RuntimeError('deployment receipt exists; inspect before any retry')
    blob = (here / 'deployment-bundles/src-v004-lily.tar.gz').read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise RuntimeError('prepared archive changed')
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
         '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', HOST,
         shlex.join(['/usr/bin/python3', '-c', REMOTE, ROOT, SHA256])],
        input=blob, capture_output=True, timeout=90, check=True)
    value = json.loads(result.stdout)
    if value['archive_sha256'] != SHA256 or not value['uploaded']:
        raise RuntimeError('invalid deployment receipt')
    with receipt.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
