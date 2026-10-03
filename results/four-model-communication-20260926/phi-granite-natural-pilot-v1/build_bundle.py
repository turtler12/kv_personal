"""Freeze the authorized H100 experiment code, configuration, and public text."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

import pilot_driver
import resource_guard
import fresh_adapter_init

ROOT = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1')


def binding(local, remote):
    return {'path': str(remote), 'bytes': local.stat().st_size,
            'sha256': hashlib.sha256(local.read_bytes()).hexdigest()}


def make_protocol(stage):
    prior = json.loads((ROOT.parent / 'native-relative-transfer-v1/protocol-h100-v1.json').read_text())
    return {
        'schema': pilot_driver.SCHEMA, 'worker_id': 'h100',
        'source_alias': 'phi3', 'target_alias': 'granite', 'seed': 2026100103,
        'train_cases': 128, 'validation_cases': 32, 'case_count': 160,
        'updates': 128, 'scored_tokens': 64,
        'timeout_seconds': 3600,
        'stage_timeout_seconds': {'source': 900, 'initialization_scratch': 1200, 'recipient': 1200},
        'checkpoint_load_dtype': 'float16', 'source_execution_dtype': 'float16',
        'target_execution_dtype': 'float32', 'attention': 'eager',
        'optimizer': {'name': 'AdamW', 'lr': 1e-5, 'eps': 1e-6, 'weight_decay': 0.01,
                      'foreach': False, 'clip_norm': 1.0},
        'objective': {'ce': 1.0, 'kl_native_to_mapped': 1.0, 'normalized_prefix_cache_mse': 0.02},
        'dimensions': dict(fresh_adapter_init.DIMENSIONS),
        'initialization': {'cases': 16, 'seed': 2026100103, 'ridge': 0.01, 'maximum_tokens': 16384},
        'memory_preflight': {'scratch_updates': 1, 'process_ceiling_bytes': 43 << 30,
                             'allocator_limit_bytes': 44 << 30, 'rebuild_after': True},
        'checkpoint_steps': [0, 128], 'sole_evaluation_step': 128,
        'comparison_baselines': ['initializer'], 'arms': prior['arms'], 'parity': prior['parity'],
        'validation_gates_per_bucket': {
            'minimum_mean_nll_gap_improvement': 0.1, 'minimum_mean_teacher_kl_improvement': 0.1,
            'minimum_joint_improved_cases': 10, 'source_control_mean_nll_and_kl_strict_advantage': True,
            'minimum_cases_beating_all_controls': 10},
        'absolute_diagnostic_gates_per_bucket': {'maximum_nll_gap': 0.02, 'maximum_teacher_kl': 0.02},
        'cuda': {'device': 'cuda:0', 'gpu_uuid': 'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e',
                 'protected_pid': 68068, **resource_guard.LIMITS},
        'lock': prior['lock'], 'runtime_versions': dict(resource_guard.VERSIONS),
        'output_root': str(REMOTE / 'attempt-v1/h100'),
        'code': {key: binding(stage / name, REMOTE / 'code-v1' / name)
                 for key, name in pilot_driver.CODE_FILES.items()},
        'manifest': binding(stage / 'roster-manifest-v1.json', REMOTE / 'code-v1/roster-manifest-v1.json'),
        'data': binding(stage / 'cases-v1.json', REMOTE / 'code-v1/cases-v1.json'),
        'plan': binding(stage / 'PLAN.md', REMOTE / 'code-v1/PLAN.md'),
        'training_authorized': True, 'quality_certified': False, 'promotion_allowed': False,
    }


def main():
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name in [*pilot_driver.CODE_FILES.values(), 'cases-v1.json', 'roster-manifest-v1.json', 'PLAN.md', 'DATA.md']:
        shutil.copyfile(ROOT / name, stage / name)
    protocol = make_protocol(stage)
    (stage / 'protocol-h100-v1.json').write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
    shutil.copyfile(stage / 'protocol-h100-v1.json', ROOT / 'protocol-h100-v1.json')
    files = [binding(path, REMOTE / 'code-v1' / path.name) for path in sorted(stage.iterdir())]
    assert len(files) == 19
    (ROOT / 'upload-manifest-v1.json').write_text(json.dumps({
        'scope': 'experiment code/config/public WikiText payload only',
        'no_model_or_cache_tensor_upload': True, 'files': files}, indent=2, sort_keys=True) + '\n')
    archive_path = ROOT / 'code-config-data-v1.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    print(json.dumps({'archive': binding(archive_path, REMOTE / archive_path.name), 'files': len(files)}, indent=2))


if __name__ == '__main__':
    main()
