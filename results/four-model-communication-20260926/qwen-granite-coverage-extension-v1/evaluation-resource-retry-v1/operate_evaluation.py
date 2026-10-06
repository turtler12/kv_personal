"""Local operator reusing the frozen, hash-checked task upload transport.

The prospective plan review approves scientific scope only. GPU dispatch also
requires a separate, immutable local independent-readiness receipt binding the
exact config, manifest, archive, driver and launcher. ``run`` checks that receipt
and repeats actual remote CPU validation before invoking the bound launcher.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path, PurePosixPath
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
REMOTE = PurePosixPath('/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-extension-v1/evaluation-resource-retry-v1')


def transport() -> Any:
    path = ROOT.parent.parent / 'qwen-phi-pre-keynorm-cuda-reference-v1/operate.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != '7061634776d878b06844d0ec4942543f7d04341b9dd7c25fb54ef287d5e7a4ab':
        raise RuntimeError('frozen upload transport changed')
    spec = importlib.util.spec_from_file_location('qwen_capture_upload_transport', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('frozen task transport unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    setattr(module, 'ROOT', ROOT)
    setattr(module, 'REMOTE_ROOT', REMOTE)
    setattr(module, 'REMOTE_CODE', REMOTE / 'code-v1')
    setattr(module, 'HOSTS', {'gh200': '192.222.58.253'})
    return module


def cpu_preflight(base: Any, config: PurePosixPath, config_sha: str) -> dict[str, Any]:
    argv = [base.REMOTE_PYTHON, '-u', str(REMOTE / 'code-v1/eval_phase.py'),
            '--config', str(config), '--config-sha256', config_sha,
            '--output', str(REMOTE / 'attempt-v1/run-v1'), '--validate-only']
    try:
        result = base._remote_command('gh200', argv, timeout=120)
    except subprocess.CalledProcessError as error:
        raise RuntimeError('remote CPU preflight failed: ' + str(error.stderr)) from error
    receipt = json.loads(result.stdout)
    expected = sorted(['continuation_scoring', 'mesh_architectures', 'mesh_rendering',
                       'resource_guard', 'roster_runtime', 'transfer_runtime', 'mesh_adapter',
                       'selected_layer_training', 'transfer_controls', 'fit_probe'])
    if (receipt.get('schema') != 'qwen-granite-coverage-extension-evaluation-cpu-validation/v1'
            or receipt.get('config_sha256') != config_sha
            or receipt.get('cpu_validation_passed') is not True
            or receipt.get('gpu_started') is not False
            or receipt.get('imported_helpers') != expected
            or any(receipt.get(key) is not False for key in ('quality_certified',
                   'qualification_allowed', 'route_qualified', 'promotion_allowed', 'winner_selected'))
            or receipt.get('torch_imported') is not True
            or receipt.get('cuda_initialized') is not False):
        raise ValueError('actual remote CPU preflight failed')
    expected_versions = {'torch': '2.7.0', 'transformers': '4.57.3',
                         'tokenizers': '0.22.2', 'jinja2': '3.1.6', 'MarkupSafe': '2.0.1'}
    version_script = ('import importlib.metadata,json\n'
                      'names=("torch","transformers","tokenizers","jinja2","MarkupSafe")\n'
                      'print(json.dumps({n:importlib.metadata.version(n) for n in names}))')
    versions = json.loads(base._remote_python('gh200', version_script, []).stdout)
    if versions != expected_versions:
        raise ValueError('frozen runtime versions changed')
    receipt['runtime_versions'] = versions
    return receipt


def validate_review(review: dict[str, Any], config_sha: str, manifest_sha: str,
                    archive_sha: str, files: dict[str, Any]) -> None:
    expected = {
        'schema': 'qwen-granite-coverage-extension-evaluation-independent-readiness/v1',
        'verdict': 'APPROVE_FIXED_EVALUATION_RUN', 'approved': True,
        'config_sha256': config_sha, 'manifest_sha256': manifest_sha,
        'archive_sha256': archive_sha,
        'driver_sha256': files['eval_phase.py']['sha256'],
        'launcher_sha256': files['launch_evaluation.py']['sha256'],
        'collector_sha256': files['collect_evaluation.py']['sha256'],
        'comparator_sha256': files['compare_extension.py']['sha256'],
        'postprocessor_sha256': files['evaluate_extension.py']['sha256'],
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
        base.upload('gh200')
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
for label in ('current_endpoint','extended_endpoint'):
    progress=run/('evaluation/'+label+'-measurements.jsonl')
    if progress.is_file():
        rows=progress.read_text().splitlines();out[label+'_rows']=len(rows)
    else:out[label+'_rows']=0
out['native_references_complete']=len(list((run/'native').glob('*.pt')))
out['gpu_owners']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True).splitlines()
print(json.dumps(out,sort_keys=True))
'''
        print(base._remote_python('gh200', script, [str(REMOTE / 'attempt-v1')]).stdout.strip())
        return
    manifest, manifest_sha, archive_sha, config_sha = base._local_bundle('gh200')
    installed = base._verify_remote('gh200', manifest_sha)
    config = REMOTE / 'code-v1/protocol-gh200-v1.json'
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
    result = base._remote_command('gh200', argv, timeout=60)
    print(result.stdout.strip())


if __name__ == '__main__':
    main()
