"""Public probe orchestration tests; every CUDA/model operation is mocked."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import run_public_prefill_rebalanced_probe_v1 as probe


def test_capture_records_aligned_geometry_and_no_grad(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 0)
    monkeypatch.setattr(probe.capacity, 'peaks', lambda: {})
    def capture(*args, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs == {'token_chunk_size': 1024}
        return {'source': torch.ones((2, 7, 16), dtype=torch.bfloat16),
                'target': torch.zeros((3, 7, 20), dtype=torch.bfloat16)}
    monkeypatch.setattr(probe.capacity, 'capture_case', capture)
    row = probe._capture_record(object(), object(), object(), {
        'context_name': 'original', 'target_prefix_tokens': 7, 'source_tokens': 11}, 49152)
    assert row['source_shape'] == [2, 7, 16]
    assert row['target_shape'] == [3, 7, 20]
    assert row['source_bytes'] == 2 * 7 * 16 * 2
    assert row['source_tokens'] == 11 and row['target_tokens'] == 7
    assert row['source_finite'] and row['target_finite']
    assert not row['source_requires_grad'] and not row['target_requires_grad']


@pytest.fixture
def admitted(monkeypatch, tmp_path):
    root = Path(probe.__file__).resolve().parents[2]
    monkeypatch.setattr(probe.smoke, 'ROOT', root)
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7')
    real_sha = probe.training.sha
    monkeypatch.setattr(probe.training, 'sha', lambda path: probe.smoke.MACHINE_SHA256
                        if path == Path('/etc/machine-id') else real_sha(path))
    manifest = tmp_path / 'public.json'
    manifest.write_text('{}')
    monkeypatch.setattr(probe.training, 'PUBLIC_MANIFEST_SHA256', real_sha(manifest))
    monkeypatch.setattr(probe.training, 'verify_runtime_versions', lambda: {'mocked': True})
    monkeypatch.setattr(probe.training, 'configure_numerical_policy', lambda: {'mocked': True})
    monkeypatch.setattr(probe.smoke, 'verify_leases', lambda env: {'leases': 9})
    def validate(path):
        assert not path.exists()
        return path
    monkeypatch.setattr(probe.smoke, 'validate_output', validate)
    capacity_sources = {'capacity.py': {'path': str(Path(probe.capacity.__file__).resolve()),
                                      'sha256': real_sha(Path(probe.capacity.__file__))}}
    monkeypatch.setattr(probe.capacity, 'source_index', lambda: dict(capacity_sources))
    def qualification(path, sha, sources):
        assert sources == capacity_sources  # Probe must not pollute exact old closure.
        return {'verified': True}
    monkeypatch.setattr(probe.capacity, 'verify_canonical_qualification', qualification)
    monkeypatch.setattr(probe.capacity, 'verify_public_inputs', lambda *args: ({}, {}))
    monkeypatch.setattr(probe.capacity, 'file_stamps', lambda inventory: {})
    monkeypatch.setattr(probe.preparation, 'load_tokenizers', lambda *args: (object(), object()))
    monkeypatch.setattr(probe.capacity, 'scripted_base', lambda tokenizer: {})
    monkeypatch.setattr(probe.cases_helper, 'extend_training_base', lambda *args: [
        {'context_name': str(i), 'target_prefix_tokens': 7, 'source_tokens': 11} for i in range(4)])
    monkeypatch.setattr(probe.capacity, 'safe_geometry', lambda contexts, budget: {'budget': budget})
    monkeypatch.setattr(probe.implementation, 'verify_rebalanced_runtime', lambda runtime, config: {'frozen': True})
    runtime = SimpleNamespace(
        source=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                                                     hidden_size=16, num_attention_heads=4)),
        target=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=3, num_key_value_heads=2,
                                                     hidden_size=20, num_attention_heads=4)))
    monkeypatch.setattr(probe.implementation.LongContextRuntime, 'from_pretrained', lambda *a, **kw: runtime)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda index: 'A100')
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    calls = []
    def record(runtime, st, tt, case, budget):
        calls.append((budget, case['context_name']))
        return {'source_shape': [2, 7, 16], 'target_shape': [3, 7, 20],
                'target_tokens': 7, 'source_tokens': 11}
    monkeypatch.setattr(probe, '_capture_record', record)
    args = dict(output=tmp_path/'output', public_manifest=manifest, source_model=tmp_path/'source',
                target_model=tmp_path/'target', canonical_qualification_done=tmp_path/'DONE.json',
                canonical_qualification_done_sha256='a'*64)
    return args, calls


def test_complete_mocked_two_budget_four_context_probe(admitted):
    args, calls = admitted
    result = probe.run(**args)
    assert calls == [(budget, str(i)) for budget in (65536, 49152) for i in range(4)]
    assert result['native_capture_passed'] is True
    assert result['full_training_capacity_proven'] is False
    assert result['parent_checkpoint_loaded'] is result['experiment_split_read'] is False
    assert len(result['records']) == 8
    assert len(list(args['output'].glob('capture-*.json'))) == 8
    reservation = args['output']/'RESERVED.json'
    assert result['reservation_sha256'] == hashlib.sha256(reservation.read_bytes()).hexdigest()
    assert not (args['output']/'FAILED.json').exists()
    with pytest.raises(AssertionError):
        probe.run(**args)


def test_failure_after_reservation_is_preserved_without_done(admitted, monkeypatch):
    args, _ = admitted
    def fail(*args):
        assert (admitted[0]['output']/'RESERVED.json').exists()
        raise RuntimeError('public rehash failure')
    monkeypatch.setattr(probe.capacity, 'verify_public_inputs', fail)
    with pytest.raises(RuntimeError, match='rehash'):
        probe.run(**args)
    failed = json.loads((args['output']/'FAILED.json').read_bytes())
    assert failed['phase']['stage'] == 'public_model_rehash'
    assert failed['full_training_capacity_proven'] is False
    assert not (args['output']/'DONE.json').exists()


def test_wrong_host_refuses_before_output(admitted, monkeypatch):
    args, _ = admitted
    monkeypatch.setattr(probe.training, 'sha', lambda path: '0'*64)
    with pytest.raises(ValueError, match='original-host'):
        probe.run(**args)
    assert not args['output'].exists()


def test_wrong_allocator_refuses_before_output(admitted, monkeypatch):
    args, _ = admitted
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', 'backend:native')
    with pytest.raises(ValueError, match='expandable_segments'):
        probe.run(**args)
    assert not args['output'].exists()


def test_changed_bf16_policy_refuses_before_output(admitted):
    args, _ = admitted
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        with pytest.raises(ValueError, match='BF16 reduction'):
            probe.run(**args)
        assert not args['output'].exists()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def test_public_model_content_rehashed_after_probe(admitted, monkeypatch):
    args, _ = admitted
    calls = []
    def rehash(*args):
        calls.append(1)
        return ({}, {}) if len(calls) == 1 else ({'changed': True}, {})
    monkeypatch.setattr(probe.capacity, 'verify_public_inputs', rehash)
    with pytest.raises(ValueError, match='content changed'):
        probe.run(**args)
    assert len(calls) == 2
    assert (args['output']/'FAILED.json').exists()
    assert not (args['output']/'DONE.json').exists()
