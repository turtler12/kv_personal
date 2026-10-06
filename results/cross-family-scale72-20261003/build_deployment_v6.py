"""Freeze the LR-only successor without importing mutable production source."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    output = HERE / 'deploy-v6.tar.gz'
    manifest_path = HERE / 'deployment-manifest-v6.json'
    assert not output.exists() and not manifest_path.exists(), 'Never overwrite a deployment'
    audit_path = HERE / 'remote-evidence/independent-development-validation-v6.json'
    audit = json.loads(audit_path.read_text())
    assert audit['protocol_valid'] is True and audit['scientific_acceptance_passed'] is False
    assert digest(audit_path.read_bytes()) == '148dd6d167a9be8cb98b029266a6f1ffec778919366d8dbdae83bce9285c8b64'
    parent_archive = HERE / 'deploy-v5.tar.gz'
    assert digest(parent_archive.read_bytes()) == '334056f3018d7a6f7e0318ec3a080fc91b2c4697444f64377d66da5cda4940d8'
    with tarfile.open(parent_archive) as archive:
        files = {}
        for member in archive.getmembers():
            stream = archive.extractfile(member)
            assert stream is not None, member.name
            files[member.name] = stream.read()
    previous_bytes = files.pop('deployment-manifest.json')
    previous = json.loads(previous_bytes)
    assert digest(previous_bytes) == digest((HERE / 'deployment-manifest-v5.json').read_bytes())
    for name, expected in previous['files'].items():
        assert digest(files[name]) == expected, name
    for name in ('prepare_lower_lr_training_v1.py', 'validate_prepared_v5.py',
                 'supervise_v7.py', 'supervise_prepare_v7.py', 'PLAN.md',
                 'build_deployment_v6.py', 'validate_results.py', 'validate_development.py',
                 'test_lower_lr_validation_v1.py'):
        files[name] = (HERE / name).read_bytes()
    files['independent-development-validation-v6.json'] = audit_path.read_bytes()
    recheck_bytes = (HERE / 'remote-evidence/independent-development-validation-v6-recheck-v1.json').read_bytes()
    recheck = json.loads(recheck_bytes)
    assert recheck['artifact_sha256']['validator'] == digest(files['validate_results.py'])
    recheck['artifact_sha256']['validator'] = audit['artifact_sha256']['validator']
    assert recheck == audit, 'Rechecked parent results differ from original audit'
    files['independent-development-validation-v6-recheck-v1.json'] = recheck_bytes
    changed_modules = sorted(name for name, data in files.items()
                             if name.startswith('research/router/')
                             and digest(data) != previous['files'].get(name))
    assert changed_modules == [], changed_modules
    manifest = {
        'version': 'src-v6',
        'parent_manifest_sha256': digest(previous_bytes),
        'reason': 'Lower learning rate from 1e-5 to 7.5e-6; preserve all production source, data and evaluation.',
        'parent_independent_development_audit_sha256': digest(audit_path.read_bytes()),
        'changed_production_modules': [],
        'files': {name: digest(data) for name, data in sorted(files.items())},
        'namespace_initializers': 'empty archive-only inits inherited from src-v5',
    }
    with manifest_path.open('x') as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write('\n')
    files['deployment-manifest.json'] = manifest_path.read_bytes()
    with tarfile.open(output, 'x:gz') as archive:
        for name, data in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(data))
    print(json.dumps({'archive_sha256': digest(output.read_bytes()),
                      'manifest_sha256': digest(manifest_path.read_bytes()),
                      'members': len(files), 'changed_modules': changed_modules}))


if __name__ == '__main__':
    main()
