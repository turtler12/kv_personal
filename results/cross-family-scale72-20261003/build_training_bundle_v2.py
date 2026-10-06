"""Bundle only the reviewed broader-training driver and immutable provenance."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    output = HERE / 'deploy-v3.tar.gz'
    manifest_path = HERE / 'deployment-manifest-v3.json'
    assert not output.exists() and not manifest_path.exists(), 'Never overwrite a deployment'
    parent_path = HERE / 'deployment-manifest-v2.json'
    parent = json.loads(parent_path.read_text())
    with tarfile.open(HERE / 'deploy-v2.tar.gz', 'r:gz') as archive:
        content = {item.name: archive.extractfile(item).read()
                   for item in archive.getmembers() if item.isfile()
                   and item.name != 'deployment-manifest.json'}
    assert set(content) == set(parent['files'])
    assert all(digest(data) == parent['files'][name] for name, data in content.items())
    for relative in (
        'research/router/research/real_kv_transfer/cross_family_scale72.py',
        'research/tests/real_kv_transfer/test_cross_family_scale72.py',
    ):
        content[relative] = (REPO / relative).read_bytes()
    for name in ('prepare_training_v2.py', 'supervise_v4.py', 'validate_prepared_v2.py'):
        content[name] = (HERE / name).read_bytes()
    content['independent-development-validation-v1.json'] = (
        HERE / 'remote-evidence/independent-development-validation-v1.json').read_bytes()
    manifest = {
        'version': 'src-v3', 'parent_manifest_sha256': digest(parent_path.read_bytes()),
        'reason': 'Double training identities after validated development rejection; preserve frozen evaluation and all acceptance gates.',
        'files': {name: digest(data) for name, data in sorted(content.items())},
        'namespace_initializers': parent.get('namespace_initializers'),
    }
    raw = (json.dumps(manifest, indent=2) + '\n').encode()
    with manifest_path.open('xb') as stream:
        stream.write(raw)
    content['deployment-manifest.json'] = raw
    with tarfile.open(output, 'x:gz') as archive:
        for name, data in sorted(content.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode = len(data), 0o644
            archive.addfile(item, io.BytesIO(data))
    print(json.dumps({'files': len(content), 'archive_sha256': digest(output.read_bytes()),
                      'manifest_sha256': digest(raw)}))


if __name__ == '__main__':
    main()
