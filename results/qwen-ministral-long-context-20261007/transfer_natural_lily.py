"""Copy exactly four previously frozen public data files, preserving every byte."""
import datetime
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
ORIGIN = 'ubuntu@209.20.157.40'
DESTINATION = 'ubuntu@68.209.73.165'
FILES = {
    'manifest.json': '446e45a4a2a1c0f703db6688cfac672fa2b2f52ad2f383b24250381e7ac60279',
    'train.json': '0acf54973cc55308c70a747f858f5c6c4fbec11cc1299a2203a0c61c465d957e',
    'dev.json': '26310708d9aebeed4bdf242e66807b956d2357eacfe8016913308ad86477a320',
    'final.json': '9cf829d7df6e2f5e0830472e453c949bbbd6943571dd341cc77d56295ef017eb',
}


def verified_members(raw, expected):
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != set(expected):
            raise ValueError('archive membership differs from the four frozen files')
        result = {}
        for member in members:
            if not member.isfile():
                raise ValueError('archive contains a non-regular file')
            data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected[member.name]:
                raise ValueError('frozen data hash mismatch: ' + member.name)
            result[member.name] = data
    return result


def main():
    import inspect
    here = Path(__file__).resolve().parent
    intent_path = here / 'natural-v001-lily-transfer-intent.json'
    intent = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  source_host=ORIGIN, destination_host=DESTINATION, files=FILES,
                  destination=ROOT + '/natural-data-v001', status='inspect-before-retry',
                  final_outcomes_seen=False, gpu_work=False)
    with intent_path.open('x') as stream:
        json.dump(intent, stream, indent=2)
    download = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', ORIGIN,
                shlex.join(['tar', '-czf', '-', '-C', ROOT + '/natural-data-v001', *FILES])]
    raw = subprocess.run(download, capture_output=True, timeout=90, check=True).stdout
    verified_members(raw, FILES)
    archive = here / 'deployment-bundles/natural-data-v001-original.tar.gz'
    with archive.open('xb') as stream:
        stream.write(raw)
    archive_sha = hashlib.sha256(raw).hexdigest()
    remote = 'import hashlib,io,json,sys,tarfile\nfrom pathlib import Path\n'
    remote += inspect.getsource(verified_members)
    remote += '\n' + '''
expected=json.loads(sys.argv[1])
raw=sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest()!=sys.argv[2]:
    raise ValueError('archive transport hash mismatch')
files=verified_members(raw,expected)
root=Path(sys.argv[3])
out=root/'natural-data-v001'
out.mkdir(exist_ok=False)
for name,data in files.items():
    with (out/name).open('xb') as stream:stream.write(data)
    if hashlib.sha256((out/name).read_bytes()).hexdigest()!=expected[name]:
        raise ValueError('destination verification failed')
receipt=dict(source_host=sys.argv[4],destination_host=sys.argv[5],directory=str(out),
             files=expected,archive_sha256=sys.argv[2],byte_identical=True,
             gpu_work=False,final_outcomes_seen=False,token_contract_verified=False)
with (root/'natural-v001-lily-transfer-receipt.json').open('x') as stream:
    json.dump(receipt,stream,indent=2)
print(json.dumps(receipt))
'''
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', DESTINATION,
               shlex.join(['/usr/bin/python3', '-c', remote, json.dumps(FILES),
                           archive_sha, ROOT, ORIGIN, DESTINATION])]
    response = subprocess.run(command, input=raw, capture_output=True, timeout=90, check=True)
    receipt = json.loads(response.stdout)
    if receipt['files'] != FILES or receipt['byte_identical'] is not True:
        raise RuntimeError('unexpected transfer receipt')
    (here / 'natural-v001-lily-transfer-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    intent.update(status='transferred-byte-identical', archive_sha256=archive_sha)
    intent_path.write_text(json.dumps(intent, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
