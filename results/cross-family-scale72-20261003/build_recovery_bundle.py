"""Create an immutable patch bundle from v1 plus only the reviewed repairs."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SOURCES = ('cross_family_scale72.py', 'cross_family_scale_eval.py',
           'cross_family_sparse_experiment.py')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    output = HERE / 'deploy-v2.tar.gz'
    assert not output.exists(), 'Never overwrite a deployment version'
    with tarfile.open(HERE / 'deploy-v1.tar.gz', 'r:gz') as archive:
        content = {item.name: archive.extractfile(item).read()
                   for item in archive.getmembers() if item.isfile()
                   and item.name != 'deployment-manifest.json'}
    original = json.loads((HERE / 'deployment-manifest-v1.json').read_text())
    assert set(content) == set(original['files'])
    assert all(digest(data) == original['files'][name] for name, data in content.items())
    for name in SOURCES:
        relative = 'research/router/research/real_kv_transfer/' + name
        assert relative in content
        content[relative] = (REPO / relative).read_bytes()
        test = 'research/tests/real_kv_transfer/test_' + name
        assert test in content
        content[test] = (REPO / test).read_bytes()
    for name in ('prepare_recovery_v1.py', 'supervise_v3.py'):
        content[name] = (HERE / name).read_bytes()
    manifest = {'version': 'src-v2',
                'parent_manifest_sha256': digest((HERE / 'deployment-manifest-v1.json').read_bytes()),
                'reason': 'Evaluation-only unchanged-answer control repair; original data and trained checkpoints preserved.',
                'files': {name: digest(data) for name, data in sorted(content.items())},
                'namespace_initializers': original.get('namespace_initializers')}
    manifest_bytes = (json.dumps(manifest, indent=2) + '\n').encode()
    with (HERE / 'deployment-manifest-v2.json').open('xb') as stream:
        stream.write(manifest_bytes)
    content['deployment-manifest.json'] = manifest_bytes
    with tarfile.open(output, 'x:gz') as archive:
        for name, data in sorted(content.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(data))
    print(json.dumps({'files': len(content), 'archive_sha256': digest(output.read_bytes()),
                      'manifest_sha256': digest(manifest_bytes)}))


if __name__ == '__main__':
    main()
