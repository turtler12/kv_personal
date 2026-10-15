"""Install the NFC compatibility repair alongside preserved immutable src-v004."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from deploy_transfer_lily import HOST, ROOT, REMOTE


def main():
    here = Path(__file__).resolve().parent
    prepared = json.loads((here / 'src-v005-lily-prepared.json').read_text())
    receipt_path = here / 'src-v005-lily-deployment-receipt.json'
    if receipt_path.exists():
        raise RuntimeError('deployment receipt exists; inspect before retry')
    blob = (here / 'deployment-bundles/src-v005-lily.tar.gz').read_bytes()
    expected = prepared['archive_sha256']
    if hashlib.sha256(blob).hexdigest() != expected:
        raise RuntimeError('prepared archive changed')
    remote = REMOTE.replace('src-v004', 'src-v005')
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', HOST,
         shlex.join(['/usr/bin/python3', '-c', remote, ROOT, expected])],
        input=blob, capture_output=True, timeout=45, check=True)
    receipt = json.loads(result.stdout)
    if (receipt.get('archive_sha256') != expected
            or receipt.get('files') != prepared['files']
            or receipt.get('uploaded') is not True):
        raise RuntimeError('unexpected deployment receipt')
    with receipt_path.open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
