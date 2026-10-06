"""Build immutable V9 runtime repair while retaining every production byte."""

import hashlib
import io
import json
from pathlib import Path
import tarfile


HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    files = {}
    with tarfile.open(HERE / 'deploy-v7.tar.gz') as archive:
        for member in archive:
            if member.isfile() and member.name != 'deployment-manifest.json':
                stream = archive.extractfile(member)
                assert stream is not None
                files[member.name] = stream.read()
    parent = json.loads((HERE / 'deployment-manifest-v7.json').read_text())
    assert {name: digest(data) for name, data in files.items()} == parent['files']
    new_sources = [
        'PLAN.md', 'PREPARATION-v8-FAILURE.md', 'build_deployment_v8.py',
        'prepare_rank128_training_v2.py', 'validate_prepared_v7.py',
        'supervise_prepare_v9.py', 'supervise_v9.py',
        'verify_rank128_step0_v2.py', 'test_verify_rank128_step0_v2.py',
        'validate_results_v9.py', 'validate_development_v9.py',
        'validate_smoke_v3.py', 'validate_training_v3.py', 'validate_selection_v3.py',
        'test_rank128_v9_protocol.py', 'test_validate_rank128_iteration_v2.py',
    ]
    for name in new_sources:
        files[name] = (HERE / name).read_bytes()
    for name in (
        'campaign-v7-development-tokenizer-audit.json',
        'prepare-v8-launch.json', 'prepare-v8-supervisor.json',
        'prepare-v8-exit.json', 'prepare-v8.log',
    ):
        files[name] = (HERE / 'remote-evidence' / name).read_bytes()
    production = [name for name in files if name.startswith('research/router/')]
    assert all(digest(files[name]) == parent['files'][name] for name in production)
    assert digest(files['validate_results.py']) == '52a993b85f0f3f839f7e1b112be694d64067e661c3041977f0df6b93fdb6a0b3'
    manifest = {
        'version': 'src-v8',
        'reason': 'Runtime-only repair of failed V8 CPU preparation: package omitted parent tokenizer audit, preserve rank-128 design and all evidence.',
        'parent_manifest_sha256': digest((HERE / 'deployment-manifest-v7.json').read_bytes()),
        'parent_independent_development_audit_sha256': digest(files['independent-development-validation-v7.json']),
        'precision_independent_audit_sha256': digest(files['precision-diagnostic-v2-independent-validation-v1.json']),
        'changed_production_modules': [],
        'namespace_initializers': 'empty archive-only initializers inherited from src-v7',
        'files': {name: digest(data) for name, data in sorted(files.items())},
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    with (HERE / 'deployment-manifest-v8.json').open('xb') as stream:
        stream.write(manifest_bytes)
    files['deployment-manifest.json'] = manifest_bytes
    with tarfile.open(HERE / 'deploy-v8.tar.gz', 'x:gz') as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(data))
    print(json.dumps({'entries': len(files), 'manifest_sha256': digest(manifest_bytes),
                      'archive_sha256': digest((HERE / 'deploy-v8.tar.gz').read_bytes()),
                      'changed_production_modules': []}))


if __name__ == '__main__':
    main()
