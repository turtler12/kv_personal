"""Verify and exclusively stage the exact user-approved pilot archive."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path('/home/ubuntu/model-mesh-20260926/cuda-training-pilot-v1')
ARCHIVE_SHA = 'f9e71e350723ce1bc7b6bdc3cbe90798d46fe4687410540fb7d593c354244406'
MANIFEST_SHA = '5882f657ef6103e130a328b9e7e9e71a66c0aac908b07079b18c3ece9760991d'


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b''):
        h.update(block)
    return h.hexdigest()


def binding(path):
    with path.open('rb') as stream:
        sha = digest(stream)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha}


def main():
    archive = ROOT / 'inputs-v1.tar'
    manifest_path = ROOT / 'inputs-upload-manifest-v1.json'
    archive_record = binding(archive)
    manifest_record = binding(manifest_path)
    if (archive_record['sha256'] != ARCHIVE_SHA
            or archive_record['bytes'] != 3987968000
            or manifest_record['sha256'] != MANIFEST_SHA):
        raise ValueError('Approved upload hash or size changed')
    authorization = ROOT / 'user-cache-upload-authorization-20260929.json'
    approved = json.loads(authorization.read_text())
    if (approved['payload']['sha256'] != ARCHIVE_SHA
            or approved['payload']['bytes'] != 3987968000
            or approved['destination'] != f'ubuntu@192.222.58.253:{ROOT}/'):
        raise ValueError('Authorization record does not bind this payload/destination')
    for name in ('inputs', 'input-evidence', 'core-v1', 'cuda-v1',
                 'inputs-staging-receipt-v1.json'):
        if (ROOT / name).exists() or (ROOT / name).is_symlink():
            raise ValueError(f'Refusing to overwrite existing path: {name}')
    if ROOT.is_symlink() or ROOT.resolve() != ROOT:
        raise ValueError('Task root must resolve exactly')
    manifest = json.loads(manifest_path.read_text())
    records = {row['path']: row for row in manifest['files']}
    if len(records) != 99 or len(manifest['files']) != 99:
        raise ValueError('Expected exactly 99 distinct manifest records')
    records[manifest_path.name] = {
        'path': manifest_path.name, 'bytes': manifest_record['bytes'],
        'sha256': MANIFEST_SHA,
    }
    with tarfile.open(archive, 'r:') as tar:
        members = tar.getmembers()
        if len(members) != 100 or {m.name for m in members} != set(records):
            raise ValueError('Archive member closure changed')
        for member in members:
            relative = Path(member.name)
            target = ROOT / relative
            if (not member.isfile() or relative.is_absolute() or '..' in relative.parts
                    or str(relative) != member.name or target.resolve() != target
                    or not target.is_relative_to(ROOT)
                    or member.size != records[member.name]['bytes']):
                raise ValueError(f'Unsafe or changed member: {member.name}')
            with tar.extractfile(member) as stream:
                if digest(stream) != records[member.name]['sha256']:
                    raise ValueError(f'Archive member hash changed: {member.name}')
        for member in members:
            if member.name == manifest_path.name:
                continue  # Already uploaded and checked; preserve its original inode.
            target = ROOT / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination, length=8 << 20)
            actual = binding(target)
            if (actual['sha256'] != records[member.name]['sha256']
                    or actual['bytes'] != records[member.name]['bytes']):
                raise ValueError(f'Staged member verification failed: {member.name}')
    staged = []
    for name in ('inputs', 'input-evidence', 'core-v1'):
        staged.extend(str(p.relative_to(ROOT)) for p in (ROOT / name).rglob('*')
                      if p.is_file())
    if set(staged) != set(records) - {manifest_path.name}:
        raise ValueError('Unexpected staged file closure')
    tensors = [name for name in staged if name.endswith('.pt')]
    if (len(tensors) != 73
            or sum(name.startswith('inputs/train-capture/tensors/') for name in tensors) != 65
            or sum(name.startswith('inputs/dev-capture/tensors/') for name in tensors) != 8):
        raise ValueError('Staged tensor inventory changed')
    receipt = {
        'schema': 'cuda-training-pilot-input-staging/v1',
        'finished_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'archive': archive_record, 'manifest': manifest_record,
        'authorization': binding(authorization), 'staging_script': binding(Path(__file__)),
        'verified_archive_members': 100, 'staged_files': 99,
        'training_tensors': 65, 'development_tensors': 8,
        'safe_extraction': True, 'all_member_hashes_verified': True,
        'all_staged_file_hashes_verified': True, 'exact_staged_closure': True,
        'disk_free_bytes': shutil.disk_usage(ROOT).free,
        'gpu_started': False, 'quality_certified': False,
    }
    with (ROOT / 'inputs-staging-receipt-v1.json').open('x') as out:
        json.dump(receipt, out, indent=2, sort_keys=True)
        out.write('\n')
    print(json.dumps(receipt, sort_keys=True))


if __name__ == '__main__':
    main()
