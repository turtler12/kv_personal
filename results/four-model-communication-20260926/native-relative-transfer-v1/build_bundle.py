"""Freeze the code/config/evaluation-only upload for the two authorized hosts."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

ROOT = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/native-relative-transfer-v1')
FILES = {'driver': 'transfer_driver.py', 'launch': 'transfer_launch.py',
         'runtime': 'transfer_runtime.py', 'scoring': 'continuation_scoring.py',
         'controls': 'transfer_controls.py', 'prepare': 'prepare_data.py',
         'roster_runtime': 'roster_runtime.py', 'resource_guard': 'resource_guard.py',
         'mesh_adapter': 'mesh_adapter.py', 'mesh_architectures': 'mesh_architectures.py',
         'mesh_rendering': 'mesh_rendering.py'}


def binding(local, remote):
    return {'path': str(remote), 'bytes': local.stat().st_size,
            'sha256': hashlib.sha256(local.read_bytes()).hexdigest()}


def main():
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name in [*FILES.values(), 'cases-v1.json', 'roster-manifest-v1.json', 'PLAN.md', 'DATA.md']:
        shutil.copyfile(ROOT / name, stage / name)
    code = {key: binding(stage / name, REMOTE / 'code-v1' / name) for key, name in FILES.items()}
    for host in ('gh200', 'h100'):
        old = json.loads((ROOT.parent / 'native-roster-preflight-v1' / f'protocol-{host}-v4.json').read_text())
        checkpoint = {'path': '/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/inputs/mps-qwen-phi-train-multiquery-v1-memory4/step-04608.pt',
                      'bytes': 392225205, 'sha256': '222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137'}
        protocol = {'schema': 'native-relative-transfer-protocol/v1', 'worker_id': host,
            'source_alias': 'qwen3', 'recipient_aliases': ['phi3'] if host == 'gh200' else ['phi3', 'granite', 'olmo2'],
            'source_load_dtype': 'float16', 'recipient_load_dtype': 'float16',
            'recipient_execution_dtype': 'float32', 'attention': 'eager', 'case_count': 32,
            'scored_tokens': 64, 'seed': 2026093004, 'timeout_seconds': 3600,
            'cuda': old['cuda'], 'lock': old['lock'], 'runtime_versions': old['runtime_versions'],
            'output_root': str(REMOTE / 'attempt-v1' / host), 'code': code,
            'manifest': binding(stage / 'roster-manifest-v1.json', REMOTE / 'code-v1' / 'roster-manifest-v1.json'),
            'data': binding(stage / 'cases-v1.json', REMOTE / 'code-v1' / 'cases-v1.json'),
            'plan': binding(stage / 'PLAN.md', REMOTE / 'code-v1' / 'PLAN.md'),
            'checkpoint': checkpoint, 'parity': {'nll_tolerance': 0.0001, 'kl_tolerance': 0.00001,
                                                'exact_argmax': True},
            'arms': ['native_cached', 'mapped_correct_source', 'physical_source_zero',
                     'shuffled_source', 'frozen_untrained_mapper'],
            'diagnostic_gates_per_bucket': {'mapped_nll_delta_maximum': 0.02, 'mapped_kl_maximum': 0.02,
                'correct_source_nll_and_kl_strictly_lower_than_each_control': True},
            'cross_host_phi_gate': {'maximum_nll_difference': 0.001, 'exact_target_ids': True,
                                  'exact_native_argmax': True, 'exact_parameters': True},
            'training_authorized': False, 'quality_certified': False, 'promotion_allowed': False}
        (stage / f'protocol-{host}-v1.json').write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
        shutil.copyfile(stage / f'protocol-{host}-v1.json', ROOT / f'protocol-{host}-v1.json')
    inventory = [binding(p, REMOTE / 'code-v1' / p.name) for p in sorted(stage.iterdir())]
    (ROOT / 'upload-manifest-v1.json').write_text(json.dumps({'scope': 'experiment code/config/public evaluation text only',
        'no_model_or_private_cache_tensor_upload': True, 'files': inventory}, indent=2, sort_keys=True) + '\n')
    with tarfile.open(ROOT / 'code-config-evaluation-v1.tar.gz', 'w:gz') as archive:
        for p in sorted(stage.iterdir()):
            archive.add(p, arcname=p.name, recursive=False)
    print(json.dumps({'archive': binding(ROOT / 'code-config-evaluation-v1.tar.gz', REMOTE / 'code-config-evaluation-v1.tar.gz'),
        'files': len(inventory)}, indent=2))


if __name__ == '__main__':
    main()
