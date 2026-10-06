"""Build src-v5 from the immutable v4 archive after numerical proof passes."""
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
    output = HERE / 'deploy-v5.tar.gz'
    manifest_path = HERE / 'deployment-manifest-v5.json'
    assert not output.exists() and not manifest_path.exists(), 'Never overwrite a deployment'
    audit_path = HERE / 'remote-evidence/ridge-diagnostic-v1-validation.json'
    audit = json.loads(audit_path.read_text())
    assert all(audit[key] is True for key in (
        'validation_passed', 'numerical_defect_confirmed', 'fp64_repair_supported'))
    parent_archive = HERE / 'deploy-v4.tar.gz'
    assert digest(parent_archive.read_bytes()) == 'd4eb1c63d9f039cf64ac5b3f19562a22e72a29e1f8be96207f65fd76d1926119'
    with tarfile.open(parent_archive) as archive:
        files = {member.name: archive.extractfile(member).read() for member in archive.getmembers()}
    previous = json.loads(files.pop('deployment-manifest.json'))
    for name, expected in previous['files'].items():
        assert digest(files[name]) == expected, name
    updates = [
        'research/router/research/real_kv_transfer/cross_family_prefill.py',
        'research/router/research/real_kv_transfer/cross_family_scale72.py',
        'research/tests/real_kv_transfer/test_cross_family_scale72.py',
        'research/tests/real_kv_transfer/test_cross_family_ridge_precision.py',
    ]
    for name in updates:
        files[name] = (REPO / name).read_bytes()
    for name in ('prepare_fp64_training_v1.py', 'validate_prepared_v4.py', 'supervise_v6.py', 'supervise_prepare_v6.py',
                 'PLAN.md', 'build_deployment_v5.py', 'validate_ridge_diagnostic_v1.py'):
        files[name] = (HERE / name).read_bytes()
    files['independent-development-validation-v5.json'] = (
        HERE / 'remote-evidence/independent-development-validation-v5.json').read_bytes()
    files['ridge-diagnostic-v1-validation.json'] = audit_path.read_bytes()
    changed_modules = sorted(Path(name).name for name, data in files.items()
                             if name.startswith('research/router/')
                             and digest(data) != previous['files'].get(name))
    assert changed_modules == ['cross_family_prefill.py', 'cross_family_scale72.py']
    manifest = {
        'version': 'src-v5',
        'parent_manifest_sha256': digest((HERE / 'deployment-manifest-v4.json').read_bytes()),
        'reason': 'Repair proven FP32 ridge accumulation error; preserve objective, paired training, inference and evaluation.',
        'ridge_diagnostic_independent_audit_sha256': digest(audit_path.read_bytes()),
        'files': {name: digest(data) for name, data in sorted(files.items())},
        'namespace_initializers': 'empty archive-only inits inherited from src-v4',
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
