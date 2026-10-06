import json

import pytest

import supervise_v11 as supervisor


def test_stage_command_freezes_two_pass_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(supervisor, 'ROOT', tmp_path)
    monkeypatch.setattr(supervisor, 'SOURCE', tmp_path / 'src-v10')
    monkeypatch.setattr(supervisor, 'OUTPUT', tmp_path / 'campaign-v11')
    command = supervisor.stage_base({'source': '/models/llama', 'target': '/models/qwen'})
    assert command[command.index('--steps') + 1] == '1024'
    assert command[command.index('--rank') + 1] == '64'
    assert command[command.index('--lr') + 1] == '7.5e-6'
    assert command[command.index('--mapper-training') + 1] == 'residual-only'


def proof(tmp_path):
    source = tmp_path / 'src-v10'
    output = tmp_path / 'campaign-v11'
    (source).mkdir()
    (output / 'train').mkdir(parents=True)
    (source / 'deployment-manifest.json').write_text('{}')
    (source / 'verify_residual_two_pass_v1.py').write_text('proof\n')
    checkpoints = {f'step-{step:05d}.pt': str(step) * 64 for step in range(0, 1025, 128)}
    (output / 'train/DONE.json').write_text(json.dumps({'checkpoint_sha256': checkpoints}))
    value = {
        'schema_version': 'scale72-residual-two-pass-checkpoint-proof/v1',
        'validation_passed': True, 'cpu_only': True, 'campaign': 'campaign-v11',
        'parent_campaign': 'campaign-v10', 'step0_matches_v10_all_state': True,
        'step512_matches_v10_all_state': True, 'first_pass_case_order_matches_v10': True,
        'each_training_case_visited_twice': True,
        'frozen_state_bit_identical_all_checkpoints': True,
        'all_floating_state_finite': True, 'training_updates': 1024,
        'checkpoint_steps': list(range(0, 1025, 128)), 'checkpoint_sha256': checkpoints,
        'source_manifest_sha256': supervisor.sha(source / 'deployment-manifest.json'),
        'script_sha256': supervisor.sha(source / 'verify_residual_two_pass_v1.py'),
    }
    return source, output, value


def test_checkpoint_proof_admission_and_mutations(monkeypatch, tmp_path):
    source, output, value = proof(tmp_path)
    monkeypatch.setattr(supervisor, 'SOURCE', source)
    monkeypatch.setattr(supervisor, 'OUTPUT', output)
    supervisor.validate_checkpoint_proof(value)
    for field, mutation in (
        ('step512_matches_v10_all_state', False),
        ('each_training_case_visited_twice', False),
        ('training_updates', 512),
    ):
        changed = dict(value)
        changed[field] = mutation
        with pytest.raises(AssertionError):
            supervisor.validate_checkpoint_proof(changed)
