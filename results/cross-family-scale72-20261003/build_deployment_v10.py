"""Freeze the bounded residual-only second-pass code while preserving all unrelated production modules."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def digest(value):
    return hashlib.sha256(value).hexdigest()


def main():
    files = {}
    parent = json.loads((HERE / 'deployment-manifest-v9.json').read_text())
    with tarfile.open(HERE / 'deploy-v9.tar.gz') as archive:
        for member in archive:
            if member.isfile() and member.name != 'deployment-manifest.json':
                stream = archive.extractfile(member)
                assert stream is not None
                files[member.name] = stream.read()
    assert {name: digest(raw) for name, raw in files.items()} == parent['files']
    for name in (
        'PLAN.md', 'dev-next-iteration-analysis-v6.md', 'DEVELOPMENT-v10-RESULTS.md',
        'build_deployment_v10.py', 'residual_two_pass_protocol_v1.py',
        'prepare_residual_two_pass_v1.py', 'validate_prepared_v9.py', 'supervise_v11.py',
        'verify_residual_two_pass_v1.py', 'test_verify_residual_two_pass_v1.py',
        'test_residual_two_pass_protocol_v1.py', 'test_supervise_v11.py',
        'test_validate_training_v7.py', 'test_validate_two_pass_v1.py',
        'validate_prelaunch_v11.py', 'validate_results_v11.py', 'validate_development_v11.py',
        'validate_smoke_v6.py', 'validate_training_v7.py', 'validate_selection_v5.py',
        'validate_ridge_v11.py', 'validate_training_v6.py', 'validate_selection_v4.py',
    ):
        files[name] = (HERE / name).read_bytes()
    for name in ('independent-development-validation-v10.json',
                 'campaign-v10-completed-cpu-audits.json',
                 'campaign-v10-checkpoint-hash-validation-v1.json'):
        files[name] = (HERE / 'remote-evidence' / name).read_bytes()
    driver = 'research/router/research/real_kv_transfer/cross_family_scale72.py'
    files[driver] = (REPO / driver).read_bytes()
    test = 'research/tests/real_kv_transfer/test_cross_family_scale72_two_pass.py'
    files[test] = (REPO / test).read_bytes()
    changed = [name for name in parent['files'] if name.startswith('research/router/')
               and digest(files[name]) != parent['files'][name]]
    assert changed == [driver], changed
    manifest = {
        'version': 'src-v10', 'reason': 'V10 one-factor training budget 512 to 1024; frozen evaluation and residual-only policy.',
        'parent_manifest_sha256': digest((HERE / 'deployment-manifest-v9.json').read_bytes()),
        'changed_production_modules': changed,
        'namespace_initializers': parent['namespace_initializers'],
        'files': {name: digest(raw) for name, raw in sorted(files.items())},
    }
    raw_manifest = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    with (HERE / 'deployment-manifest-v10.json').open('xb') as stream:
        stream.write(raw_manifest)
    files['deployment-manifest.json'] = raw_manifest
    with tarfile.open(HERE / 'deploy-v10.tar.gz', 'x:gz') as archive:
        for name, raw in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(raw), 0o644
            archive.addfile(member, io.BytesIO(raw))
    print(json.dumps({'entries': len(files), 'manifest_sha256': digest(raw_manifest),
                      'archive_sha256': digest((HERE / 'deploy-v10.tar.gz').read_bytes()),
                      'changed_production_modules': changed}))


if __name__ == '__main__':
    main()
