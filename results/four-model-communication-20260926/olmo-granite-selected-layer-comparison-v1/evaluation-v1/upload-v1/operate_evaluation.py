"""Local operator reusing the frozen, hash-checked task upload transport."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath('/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/evaluation-v1')
MANIFEST_SCHEMA = 'olmo-granite-selected-layer-comparison-evaluation-upload-manifest/v1'
EXACT_FILES = 51
EXPECTED_FILES = frozenset({
    'PLAN.md', 'accepted_target_model_manifest.json', 'baseline_evaluation_acceptance.json',
    'baseline_evaluation_config.json', 'baseline_evaluation_physical_closure.json',
    'baseline_evaluation_result.json', 'baseline_training_acceptance.json',
    'baseline_training_physical_closure.json', 'baseline_training_result.json',
    'build_bundle.py', 'calibration_acceptance.json', 'calibration_physical_closure.json',
    'calibration_result.json', 'capture_acceptance.json', 'capture_physical_closure.json',
    'capture_result.json', 'checkpoint_stat_identities.json', 'collect_evaluation.py',
    'compare_selected_layers.py', 'continuation_scoring.py', 'eval_phase.py', 'fit_probe.py',
    'fresh_dev_acceptance.json', 'fresh_dev_cases.json', 'initialization_acceptance.json',
    'initialization_physical_closure.json', 'initialization_result.json', 'launch_evaluation.py',
    'manifest.json', 'mesh_adapter.py', 'mesh_architectures.py', 'mesh_rendering.py',
    'normalized_depth_metadata.json', 'normalized_depth_seeded_control_proof.json',
    'normalized_depth_seeded_metadata.json', 'operate_evaluation.py', 'plan_approval.json',
    'primary_monotone_metadata.json', 'primary_monotone_seeded_control_proof.json',
    'primary_monotone_seeded_metadata.json', 'prospective_inputs.json', 'protocol-h100-v1.json',
    'resource_guard.py', 'roster_runtime.py', 'selected_layer_training.py', 'source_manifest.json',
    'training_acceptance.json', 'training_physical_closure.json', 'training_result.json',
    'transfer_controls.py', 'transfer_runtime.py',
})


def transport() -> Any:
    path = ROOT.parent.parent / 'qwen-phi-pre-keynorm-cuda-reference-v1/operate.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != '7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab':
        raise RuntimeError('frozen upload transport changed')
    spec = importlib.util.spec_from_file_location('olmo_upload_transport', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('frozen task transport unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    setattr(module, 'ROOT', ROOT)
    setattr(module, 'REMOTE_ROOT', REMOTE)
    setattr(module, 'REMOTE_CODE', REMOTE / 'code-v1')
    setattr(module, 'HOSTS', {'h100': '192.222.52.111'})
    return module


def _safe_name(name: str) -> bool:
    return bool(name) and name not in {'.', '..'} and Path(name).name == name and '/' not in name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _local_bundle(worker: str) -> tuple[dict[str, Any], str, str, str]:
    manifest_path = ROOT / 'upload-manifest-v1.json'
    archive_path = ROOT / 'code-config-data-v1.tar.gz'
    protocol_path = ROOT / f'protocol-{worker}-v1.json'
    manifest = json.loads(manifest_path.read_bytes())
    files = manifest.get('files')
    if (
        set(manifest) != {
            'schema', 'remote_directory', 'contains_tensors', 'files', 'archive',
            'quality_certified', 'qualification_allowed', 'route_qualified',
            'promotion_allowed', 'winner_selected',
        }
        or manifest.get('schema') != MANIFEST_SCHEMA
        or manifest.get('remote_directory') != str(REMOTE / 'code-v1')
        or manifest.get('contains_tensors') is not False
        or any(manifest.get(key) is not False for key in (
            'quality_certified', 'qualification_allowed', 'route_qualified',
            'promotion_allowed', 'winner_selected',
        ))
        or not isinstance(files, dict)
        or len(files) != EXACT_FILES
        or set(files) != EXPECTED_FILES
        or any(Path(name).suffix not in {'.py', '.json', '.md'} for name in files)
    ):
        raise ValueError('invalid selected-layer evaluation upload manifest')
    archive_binding = manifest.get('archive')
    if archive_path.is_symlink() or not archive_path.is_file() or archive_binding != {
        'path': str(REMOTE / archive_path.name),
        'bytes': archive_path.stat().st_size,
        'sha256': _sha256(archive_path),
    }:
        raise ValueError('archive binding changed')
    for name, binding in files.items():
        local = ROOT / 'upload-v1' / name
        if (
            not isinstance(name, str)
            or not _safe_name(name)
            or not isinstance(binding, dict)
            or set(binding) != {'path', 'bytes', 'sha256'}
            or local.is_symlink()
            or not local.is_file()
            or binding != {
                'path': str(REMOTE / 'code-v1' / name),
                'bytes': local.stat().st_size,
                'sha256': _sha256(local),
            }
        ):
            raise ValueError(f'invalid staged evaluation file: {name}')
    if (
        protocol_path.is_symlink()
        or not protocol_path.is_file()
        or protocol_path.name not in files
        or _sha256(protocol_path) != files[protocol_path.name]['sha256']
    ):
        raise ValueError('protocol is not the exact staged protocol')
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != EXACT_FILES or {member.name for member in members} != set(files):
            raise ValueError('archive member set changed')
        for member in members:
            if not member.isfile() or not _safe_name(member.name):
                raise ValueError(f'unsafe archive member: {member.name}')
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f'unreadable archive member: {member.name}')
            payload = stream.read()
            if files[member.name] != {
                'path': str(REMOTE / 'code-v1' / member.name),
                'bytes': len(payload),
                'sha256': hashlib.sha256(payload).hexdigest(),
            }:
                raise ValueError(f'archive binding changed: {member.name}')
    protocol = json.loads(protocol_path.read_bytes())
    if protocol.get('worker_id') != worker:
        raise ValueError('worker protocol changed')
    return manifest, _sha256(manifest_path), _sha256(archive_path), _sha256(protocol_path)


REMOTE_VERIFY = r'''
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]);code=pathlib.Path(sys.argv[2]);wanted=sys.argv[3];expected=set(json.loads(sys.argv[4]))
mp=root/'upload-manifest-v1.json'
if mp.is_symlink() or not mp.is_file() or hashlib.sha256(mp.read_bytes()).hexdigest()!=wanted:raise RuntimeError('manifest missing or changed')
m=json.loads(mp.read_bytes());files=m.get('files');flags=('quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')
if set(m)!={'schema','remote_directory','contains_tensors','files','archive',*flags} or any(m.get(k) is not False for k in flags) or m.get('schema')!='olmo-granite-selected-layer-comparison-evaluation-upload-manifest/v1' or m.get('remote_directory')!=str(code) or m.get('contains_tensors') is not False or not isinstance(files,dict) or len(files)!=51 or set(files)!=expected or any(pathlib.PurePath(x).suffix not in {'.py','.json','.md'} for x in files):raise RuntimeError('manifest contract changed')
ap=root/'code-config-data-v1.tar.gz'
if ap.is_symlink() or not ap.is_file() or m.get('archive')!={'path':str(ap),'bytes':ap.stat().st_size,'sha256':hashlib.sha256(ap.read_bytes()).hexdigest()}:raise RuntimeError('archive binding changed')
for name,binding in files.items():
 if not name or pathlib.PurePath(name).name!=name or '/' in name:raise RuntimeError('unsafe filename')
 path=code/name
 if path.is_symlink() or not path.is_file():raise RuntimeError('installed file missing: '+name)
 if binding!={'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}:raise RuntimeError('installed binding changed: '+name)
print(json.dumps({'verified':True,'files':len(files),'manifest_sha256':wanted},sort_keys=True))
'''


def _verify_remote(base: Any, manifest_sha: str) -> dict[str, Any]:
    result = base._remote_python(
        'h100', REMOTE_VERIFY, [str(REMOTE), str(REMOTE / 'code-v1'), manifest_sha, json.dumps(sorted(EXPECTED_FILES))]
    )
    return json.loads(result.stdout)


REMOTE_INSTALL = r'''
import hashlib,json,pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1]);code=pathlib.Path(sys.argv[2]);manifest_sha,archive_sha=sys.argv[3:5];expected=set(json.loads(sys.argv[5]))
mp=root/'upload-manifest-v1.json';ap=root/'code-config-data-v1.tar.gz'
if mp.is_symlink() or not mp.is_file() or hashlib.sha256(mp.read_bytes()).hexdigest()!=manifest_sha:raise RuntimeError('manifest transfer changed')
if ap.is_symlink() or not ap.is_file() or hashlib.sha256(ap.read_bytes()).hexdigest()!=archive_sha:raise RuntimeError('archive transfer changed')
m=json.loads(mp.read_bytes());files=m.get('files');flags=('quality_certified','qualification_allowed','route_qualified','promotion_allowed','winner_selected')
if set(m)!={'schema','remote_directory','contains_tensors','files','archive',*flags} or any(m.get(k) is not False for k in flags) or m.get('schema')!='olmo-granite-selected-layer-comparison-evaluation-upload-manifest/v1' or m.get('remote_directory')!=str(code) or m.get('contains_tensors') is not False or not isinstance(files,dict) or len(files)!=51 or set(files)!=expected or any(pathlib.PurePath(x).suffix not in {'.py','.json','.md'} for x in files):raise RuntimeError('manifest contract changed')
if m.get('archive')!={'path':str(ap),'bytes':ap.stat().st_size,'sha256':archive_sha}:raise RuntimeError('archive binding changed')
with tarfile.open(ap,'r:gz') as archive:
 members=archive.getmembers()
 if len(members)!=51 or {x.name for x in members}!=set(files):raise RuntimeError('archive member set changed')
 if any(not x.isfile() or pathlib.PurePath(x.name).name!=x.name or '/' in x.name for x in members):raise RuntimeError('unsafe archive member')
 code.mkdir(exist_ok=False)
 for member in members:
  source=archive.extractfile(member)
  if source is None:raise RuntimeError('unreadable archive member')
  payload=source.read();binding=files[member.name];target=code/member.name
  if binding!={'path':str(target),'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}:raise RuntimeError('archive binding changed')
  with target.open('xb') as stream:stream.write(payload)
print(json.dumps({'installed':True,'archive_sha256':archive_sha,'manifest_sha256':manifest_sha,'files':len(files)},sort_keys=True))
'''


def upload(base: Any) -> None:
    manifest, manifest_sha, archive_sha, protocol_sha = _local_bundle('h100')
    base._remote_python(
        'h100',
        "import pathlib,sys\np=pathlib.Path(sys.argv[1]);p.mkdir(parents=False,exist_ok=False)\n",
        [str(REMOTE)],
    )
    subprocess.run(
        [
            'scp', *base.SSH_OPTIONS, str(ROOT / 'code-config-data-v1.tar.gz'),
            str(ROOT / 'upload-manifest-v1.json'),
            f"ubuntu@{base.HOSTS['h100']}:{REMOTE}/",
        ],
        check=True,
        timeout=300,
    )
    installed = base._remote_python(
        'h100', REMOTE_INSTALL, [str(REMOTE), str(REMOTE / 'code-v1'), manifest_sha, archive_sha, json.dumps(sorted(EXPECTED_FILES))], timeout=300
    )
    print(json.dumps({
        'worker': 'h100', 'protocol_sha256': protocol_sha,
        'install': json.loads(installed.stdout),
        'verification': _verify_remote(base, manifest_sha),
        'manifest_files': len(manifest['files']),
    }, sort_keys=True))


def cpu_preflight(base: Any, config: PurePosixPath, config_sha: str) -> dict[str, Any]:
    argv = [base.REMOTE_PYTHON, '-u', str(REMOTE / 'code-v1/eval_phase.py'),
            '--config', str(config), '--config-sha256', config_sha,
            '--output', str(REMOTE / 'attempt-v1/run-v1'), '--validate-only']
    result = base._remote_command('h100', argv, timeout=120)
    receipt = json.loads(result.stdout)
    expected = sorted(['continuation_scoring', 'mesh_architectures', 'mesh_rendering',
                       'resource_guard', 'roster_runtime', 'transfer_runtime', 'mesh_adapter',
                       'selected_layer_training', 'transfer_controls', 'fit_probe'])
    if (receipt.get('config_sha256') != config_sha
            or receipt.get('cpu_validation_passed') is not True
            or receipt.get('imported_helpers') != expected
            or receipt.get('torch_imported') is not True
            or receipt.get('cuda_initialized') is not False):
        raise ValueError('actual remote CPU preflight failed')
    expected_versions = {'torch': '2.7.0', 'transformers': '4.57.3',
                         'tokenizers': '0.22.2', 'jinja2': '3.1.6', 'MarkupSafe': '2.0.1'}
    version_script = ('import importlib.metadata,json\n'
                      'names=("torch","transformers","tokenizers","jinja2","MarkupSafe")\n'
                      'print(json.dumps({n:importlib.metadata.version(n) for n in names}))')
    versions = json.loads(base._remote_python('h100', version_script, []).stdout)
    if versions != expected_versions:
        raise ValueError('frozen runtime versions changed')
    receipt['runtime_versions'] = versions
    return receipt


def validate_review(review: dict[str, Any], config_sha: str, manifest_sha: str,
                    archive_sha: str, files: dict[str, Any]) -> None:
    expected = {
        'schema': 'olmo-granite-selected-layer-comparison-evaluation-independent-readiness/v1',
        'verdict': 'APPROVE_FROZEN_EVALUATION_RUN', 'approved': True,
        'config_sha256': config_sha, 'manifest_sha256': manifest_sha,
        'archive_sha256': archive_sha,
        'driver_sha256': files['eval_phase.py']['sha256'],
        'launcher_sha256': files['launch_evaluation.py']['sha256'],
        **{key: False for key in ('quality_certified', 'qualification_allowed',
                                 'route_qualified', 'promotion_allowed', 'winner_selected')},
    }
    if any(review.get(key) != value for key, value in expected.items()):
        raise ValueError('exact bundle independent readiness is missing')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('upload', 'validate', 'run', 'status'))
    args = parser.parse_args()
    base = transport()
    if args.action == 'upload':
        upload(base)
        return
    if args.action == 'status':
        script = r'''
import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); out={}
for name in ('dispatch.json','monitor-launch.json','launch.json','exit.json'):
    p=root/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
run=root/'run-v1'
for name in ('FAILED.json','cleanup.json'):
    p=run/name; out[name]=json.loads(p.read_bytes()) if p.is_file() else None
for name in ('report.json','result.json'):
    p=run/name
    if p.is_file():
        report=json.loads(p.read_bytes()); out[name]={k:v for k,v in report.items() if k in ('classification','passed','cases','flags','projection','projections','cleanup')}
out['evaluation_rows_complete']={}
for label in ('normalized_depth','primary_monotone'):
    progress=run/f'evaluation/{label}-measurements.jsonl'
    out['evaluation_rows_complete'][label]=len(progress.read_text().splitlines()) if progress.is_file() else 0
native=run/'native/references.json'
out['native_references_frozen']=(run/'native/NATIVE-REFERENCES-FROZEN.json').is_file()
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines()
print(json.dumps(out,sort_keys=True))
'''
        print(base._remote_python('h100', script, [str(REMOTE / 'attempt-v1')]).stdout.strip())
        return
    manifest, manifest_sha, archive_sha, config_sha = _local_bundle('h100')
    installed = _verify_remote(base, manifest_sha)
    config = REMOTE / 'code-v1/protocol-h100-v1.json'
    if args.action == 'validate':
        print(json.dumps({'installed': installed, 'driver': cpu_preflight(base, config, config_sha)}, sort_keys=True))
        return
    review = json.loads((ROOT / 'independent-readiness-v1.json').read_bytes())
    validate_review(review, config_sha, manifest_sha, archive_sha, manifest['files'])
    preflight = cpu_preflight(base, config, config_sha)
    with (ROOT / 'prelaunch-cpu-preflight-v1.json').open('x') as stream:
        json.dump({'installed': installed, 'driver': preflight}, stream, indent=2, sort_keys=True)
        stream.write('\n')
    argv = [base.REMOTE_PYTHON, '-u', str(REMOTE / 'code-v1/launch_evaluation.py'),
            '--config', str(config), '--config-sha256', config_sha]
    result = base._remote_command('h100', argv, timeout=60)
    print(result.stdout.strip())


if __name__ == '__main__':
    main()
