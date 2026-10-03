"""Freeze the approved natural pilot experiment code and public text payload."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import pilot_driver

ROOT = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/natural-coverage-pilot-v1')


def binding(local, remote):
    return {'path': str(remote), 'bytes': local.stat().st_size,
            'sha256': hashlib.sha256(local.read_bytes()).hexdigest()}


def main():
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name in [*pilot_driver.CODE_FILES.values(), 'cases-v1.json', 'roster-manifest-v1.json', 'PLAN.md', 'DATA.md']:
        shutil.copyfile(ROOT / name, stage / name)
    code = {key: binding(stage / name, REMOTE / 'code-v1' / name) for key, name in pilot_driver.CODE_FILES.items()}
    old = json.loads((ROOT.parent / 'native-relative-transfer-v1' / 'protocol-gh200-v1.json').read_text())
    p = {'schema': pilot_driver.SCHEMA, 'worker_id': 'gh200', 'seed': 2026100101,
         'updates': 512, 'train_cases': 512, 'validation_cases': 32, 'case_count': 544, 'scored_tokens': 64,
         'timeout_seconds': 3600, 'stage_timeout_seconds': {'source': 1200, 'recipient': 2400},
         'training_authorized': True, 'quality_certified': False, 'promotion_allowed': False,
         'repetition_checkpoint': {'path': '/home/ubuntu/model-mesh-20260926/natural-distillation-pilot-v1/attempt-v1/gh200/run-v1/recipient/training/step-00512.pt', 'sha256': '63b19995cc09555c3fa471c910f4c7bb7332c207f980974d95263e4d8c2b6046', 'bytes': 392225017},
         'checkpoint': old['checkpoint'], 'cuda': old['cuda'], 'lock': old['lock'],
         'runtime_versions': old['runtime_versions'], 'parity': old['parity'],
         'code': code, 'output_root': str(REMOTE / 'attempt-v1' / 'gh200'),
         'manifest': binding(stage / 'roster-manifest-v1.json', REMOTE / 'code-v1' / 'roster-manifest-v1.json'),
         'data': binding(stage / 'cases-v1.json', REMOTE / 'code-v1' / 'cases-v1.json'),
         'plan': binding(stage / 'PLAN.md', REMOTE / 'code-v1' / 'PLAN.md'),
         'optimizer': {'name': 'AdamW', 'lr': 1e-5, 'eps': 1e-6, 'weight_decay': 0.01, 'foreach': False, 'clip_norm': 1.0},
         'objective': {'ce': 1.0, 'kl_native_to_mapped': 1.0, 'normalized_prefix_cache_mse': 0.02},
         'checkpoint_steps': [0, 256, 512], 'sole_evaluation_step': 512,
         'comparison_baselines': ['parent', 'repetition'],
         'first_block_reference': binding(ROOT.parent / 'natural-distillation-pilot-v1/retrieved-v1/gh200/run-v1/recipient/training/updates.jsonl',
             Path('/home/ubuntu/model-mesh-20260926/natural-distillation-pilot-v1/attempt-v1/gh200/run-v1/recipient/training/updates.jsonl')),
         'first_block_parity': {'rows': 128, 'atol': 1e-5},
         'validation_gates_per_bucket': {'minimum_mean_nll_gap_improvement': 0.1,
             'minimum_mean_teacher_kl_improvement': 0.1, 'minimum_joint_improved_cases': 10,
             'source_control_mean_nll_and_kl_strict_advantage': True, 'minimum_cases_beating_all_controls': 10},
         'absolute_diagnostic_gates_per_bucket': {'maximum_nll_gap': 0.02, 'maximum_teacher_kl': 0.02}}
    (stage / 'protocol-gh200-v1.json').write_text(json.dumps(p, indent=2, sort_keys=True) + '\n')
    shutil.copyfile(stage / 'protocol-gh200-v1.json', ROOT / 'protocol-gh200-v1.json')
    inventory = [binding(f, REMOTE / 'code-v1' / f.name) for f in sorted(stage.iterdir())]
    (ROOT / 'upload-manifest-v1.json').write_text(json.dumps({'scope': 'experiment code/config/public WikiText payload only',
        'no_model_or_cache_tensor_upload': True, 'files': inventory}, indent=2, sort_keys=True) + '\n')
    with tarfile.open(ROOT / 'code-config-data-v1.tar.gz', 'w:gz') as archive:
        for f in sorted(stage.iterdir()):
            archive.add(f, arcname=f.name, recursive=False)
    print(json.dumps({'archive': binding(ROOT / 'code-config-data-v1.tar.gz', REMOTE / 'code-config-data-v1.tar.gz'),
        'files': len(inventory)}, indent=2))

if __name__ == '__main__':
    main()
