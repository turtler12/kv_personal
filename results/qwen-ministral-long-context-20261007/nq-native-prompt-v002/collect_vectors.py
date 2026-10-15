"""Read-only collection of completed prompt-v002 logits with receipt validation."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

REMOTE = r'''
import hashlib,io,json,pathlib,sys,tarfile
d=pathlib.Path(sys.argv[1]);root=pathlib.Path('/home/ubuntu/qwen-ministral-long-context-20261007/runs')
assert d.parent==root and d.name.startswith('nq-prompt-v002-lily-gpu-')
s=json.loads((d/'supervisor-status.json').read_text());assert s['stage']=='completed' and s['returncode']==0
p=d/'result/panel';t=json.loads((p/'terminal.json').read_text());assert t['status']=='completed' and t['rows']==48
files=sorted(p.glob('*/*-first-logits.pt'));assert len(files)==144
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for f in files:
  assert not f.is_symlink() and f.stat().st_size<=2_000_000
  r=json.loads(f.with_name(f.name.replace('-first-logits.pt','-vector-receipt.json')).read_text())
  raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
  name=str(f.relative_to(p));entry=tarfile.TarInfo(name);entry.size=len(raw)
  archive.addfile(entry,io.BytesIO(raw))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--local-panel', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    compile(REMOTE, '<remote-vector-collector>', 'exec')
    command = shlex.join(['/usr/bin/python3', '-c', REMOTE, args.directory])
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                           'ubuntu@68.209.73.165', command], capture_output=True, timeout=180)
    (args.output / 'collection-stderr.txt').write_bytes(proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors='replace'))
    assert len(proc.stdout) <= 100_000_000
    with (args.output / 'vectors.tar').open('xb') as stream:
        stream.write(proc.stdout)
    receipt = {'remote_directory': args.directory,
               'archive_sha256': hashlib.sha256(proc.stdout).hexdigest(), 'files': {}}
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as archive:
        members = archive.getmembers()
        assert len(members) == len({m.name for m in members}) == 144
        for member in members:
            name = Path(member.name)
            assert member.isfile() and len(name.parts) == 2 and len(name.parts[0]) == 64
            assert all(c in '0123456789abcdef' for c in name.parts[0])
            assert name.parts[1] in {a + '-first-logits.pt' for a in ('native', 'split-native', 'no-context')}
            raw = archive.extractfile(member).read()
            record = args.local_panel / name.with_name(name.name.replace('-first-logits.pt', '-vector-receipt.json'))
            digest = hashlib.sha256(raw).hexdigest()
            assert digest == json.loads(record.read_text())['sha256']
            path = args.output / name
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as stream:
                stream.write(raw)
            receipt['files'][str(name)] = {'sha256': digest, 'bytes': len(raw)}
    (args.output / 'collection-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'files': len(receipt['files']), 'archive_sha256': receipt['archive_sha256'],
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
