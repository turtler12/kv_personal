"""Admission and duplicate-run guards for the bounded candidate supervisor."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).with_name('supervise_neighbor_margin_v1.py')
SPEC = importlib.util.spec_from_file_location('length_supervisor', PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def rejection_fixture(tmp_path):
    paths = {
        'lower_lr_audit_sha256':
            tmp_path / 'length-adaptation-evaluation-v3/independent-development-validation.json',
        'lower_lr_selection_sha256':
            tmp_path / 'length-adaptation-evaluation-v3/development/selection.json',
        'lower_lr_rows_sha256':
            tmp_path / 'length-adaptation-evaluation-v3/development/paired-rows.jsonl',
        'lower_lr_train_done_sha256': tmp_path / 'length-adaptation-v2/train/DONE.json',
        'lower_lr_prepare_done_sha256': tmp_path / 'length-adaptation-v2/prepare/DONE.json',
        'lower_lr_schedule_sha256': tmp_path / 'length-adaptation-v2/prepare/schedule.json',
    }
    write(paths['lower_lr_audit_sha256'], {
        'protocol_valid': True, 'scientific_acceptance_passed': False,
        'verdict': 'REJECTED.json', 'raw_rows': 3840, 'selected_adaptation_step': 64,
    })
    for field, path in paths.items():
        if field != 'lower_lr_audit_sha256':
            write(path, {'field': field})
    write(paths['lower_lr_selection_sha256'], {'step': 64, 'checkpoint_sha256': 'selected'})
    write(paths['lower_lr_train_done_sha256'], {'updates': 128})
    write(paths['lower_lr_prepare_done_sha256'], {
        'schedule_sha256': MODULE.sha(paths['lower_lr_schedule_sha256']),
    })
    write(tmp_path / 'length-adaptation-evaluation-v3-development-supervisor.json', {
        'status': 'development_rejected',
    })
    write(tmp_path / 'length-adaptation-evaluation-v3-development-exit.json', {
        'exit_code': 2,
    })
    audit_path = paths['lower_lr_audit_sha256']
    audit = MODULE.read(audit_path)
    audit.update(
        paired_rows_sha256=MODULE.sha(paths['lower_lr_rows_sha256']),
        selection_sha256=MODULE.sha(paths['lower_lr_selection_sha256']),
        candidate_train_done_sha256=MODULE.sha(paths['lower_lr_train_done_sha256']),
        selected_checkpoint_sha256='selected',
    )
    write(audit_path, audit)
    copied = tmp_path / 'neighbor-margin-src-v1/independent-development-validation-lower-lr-v2.json'
    copied.parent.mkdir(parents=True, exist_ok=True)
    copied.write_bytes(audit_path.read_bytes())
    return {field: MODULE.sha(path) for field, path in paths.items()}


def test_stale_exit_blocks_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, 'ROOT', tmp_path)
    monkeypatch.setattr(MODULE, 'OUTPUT', tmp_path / 'neighbor-margin-v1')
    MODULE.stage_paths('smoke')[1].write_text('{}')
    with pytest.raises(FileExistsError, match='already started'):
        MODULE.require_fresh_stage('smoke')


@pytest.mark.parametrize('pid_gpu,blocked', [(0, True), (3, True), (4, False), (7, False)])
def test_gpu_admission_protects_only_selected_devices(monkeypatch, pid_gpu, blocked):
    inventory = '\n'.join(f'{i}, GPU-{i}, 81080' for i in range(8))
    answers = iter([inventory, f'234, GPU-{pid_gpu}, existing-service'])
    monkeypatch.setattr(MODULE.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=next(answers)))
    if blocked:
        with pytest.raises(RuntimeError, match='already has a compute process'):
            MODULE.gpu_admission()
    else:
        assert MODULE.gpu_admission()['compute_processes'].endswith('existing-service')


def test_receipt_update_requires_own_pid(tmp_path):
    path = tmp_path / 'receipt.json'
    MODULE.write_new(path, {'pid': -1})
    with pytest.raises(RuntimeError, match='another supervisor'):
        MODULE.update_receipt(path, {'pid': MODULE.os.getpid()})
    assert MODULE.read(path) == {'pid': -1}


@pytest.mark.parametrize('name', ['CUBLAS_WORKSPACE_CONFIG', 'CUDA_LAUNCH_BLOCKING', 'NVIDIA_TF32_OVERRIDE'])
def test_numerical_override_is_rejected(monkeypatch, name):
    monkeypatch.setenv(name, '')
    with pytest.raises(RuntimeError, match='environment overrides'):
        MODULE.require_unset_numerical_overrides()


def test_rejected_predecessor_is_hash_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, 'ROOT', tmp_path)
    monkeypatch.setattr(MODULE, 'SOURCE', tmp_path / 'neighbor-margin-src-v1')
    policy = rejection_fixture(tmp_path)
    MODULE.verify_rejected_predecessor(policy)
    write(tmp_path / 'length-adaptation-evaluation-v3/development/selection.json', {
        'changed': True,
    })
    with pytest.raises(RuntimeError, match='evidence binding differs'):
        MODULE.verify_rejected_predecessor(policy)


def preparation_fixture(tmp_path, monkeypatch):
    source = tmp_path / 'neighbor-margin-src-v1'
    output = tmp_path / 'neighbor-margin-v1'
    monkeypatch.setattr(MODULE, 'ROOT', tmp_path)
    monkeypatch.setattr(MODULE, 'SOURCE', source)
    monkeypatch.setattr(MODULE, 'OUTPUT', output)
    write(source / 'policy.json', {'policy': True})
    (source / 'audit_neighbor_margin_preparation_v1.py').write_text('audit source\n')
    write(output / 'prepare/schedule.json', [{'update': 1}])
    write(tmp_path / 'length-adaptation-v2/prepare/schedule.json', [{'update': 1}])
    write(output / 'prepare/neighbor-negatives.json', [{'eligible_count': 1}])
    write(output / 'prepare/neighbor-negative-audit.json', {'eligible_pairs': 1})
    negative_sha = MODULE.sha(output / 'prepare/neighbor-negatives.json')
    negative_audit_sha = MODULE.sha(output / 'prepare/neighbor-negative-audit.json')
    write(output / 'config.json', {
        'neighbor_negatives_sha256': negative_sha,
        'neighbor_negative_audit_sha256': negative_audit_sha,
    })
    write(output / 'prepare/DONE.json', {
        'neighbor_negatives_sha256': negative_sha,
        'neighbor_negative_audit_sha256': negative_audit_sha,
    })
    write(output / 'prepare/independent-audit.json', {
        'schema_version': 'scale72-neighbor-margin-preparation-audit/v1',
        'validation_passed': True,
        'cpu_only': True,
        'candidate': 'neighbor-margin-v1',
        'source_version': 'neighbor-margin-src-v1',
        'script_sha256': MODULE.sha(source / 'audit_neighbor_margin_preparation_v1.py'),
        'policy_sha256': MODULE.sha(source / 'policy.json'),
        'config_sha256': MODULE.sha(output / 'config.json'),
        'prepare_done_sha256': MODULE.sha(output / 'prepare/DONE.json'),
        'schedule_sha256': MODULE.sha(output / 'prepare/schedule.json'),
        'predecessor_schedule_sha256': MODULE.sha(
            tmp_path / 'length-adaptation-v2/prepare/schedule.json'
        ),
        'neighbor_negatives_sha256': negative_sha,
        'neighbor_negative_audit_sha256': negative_audit_sha,
        'total_contexts': 256,
        'contexts_without_eligible_pairs': 0,
        'distinct_string_token_collisions': 0,
    })
    write(tmp_path / 'prepare-neighbor-margin-v1-supervisor.json', {
        'status': 'complete',
        'source_manifest_sha256': 'sourcehash',
        'policy_sha256': MODULE.sha(source / 'policy.json'),
        'completed': [{
            'stage': 'prepare', 'exit_code': 0,
            'done_sha256': MODULE.sha(output / 'prepare/DONE.json'),
        }],
    })
    return source, output


def test_gpu_phase_requires_hash_bound_independent_preparation(tmp_path, monkeypatch):
    _, output = preparation_fixture(tmp_path, monkeypatch)
    assert MODULE.verify_independent_preparation('sourcehash')['total_contexts'] == 256
    config = MODULE.read(output / 'config.json')
    config['neighbor_negatives_sha256'] = '0' * 64
    write(output / 'config.json', config)
    with pytest.raises(RuntimeError, match='preparation audit differs'):
        MODULE.verify_independent_preparation('sourcehash')


def test_production_manifest_must_match_completed_lower_lr_lineage(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, 'ROOT', tmp_path)
    manifest = tmp_path / 'src-v10/deployment-manifest.json'
    write(manifest, {'version': 'src-v10', 'files': {}})
    write(tmp_path / 'length-adaptation-v2-supervisor.json', {
        'status': 'training_complete_evaluation_pending',
        'production_source_version': 'src-v10',
        'production_manifest_sha256': MODULE.sha(manifest),
    })
    assert MODULE.verify_production_lineage(manifest) == MODULE.sha(manifest)
    write(tmp_path / 'length-adaptation-v2-supervisor.json', {
        'status': 'training_complete_evaluation_pending',
        'production_source_version': 'src-v10',
        'production_manifest_sha256': '0' * 64,
    })
    with pytest.raises(RuntimeError, match='completed lower-LR'):
        MODULE.verify_production_lineage(manifest)
