from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name('plot_development_v13.py')


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def _module() -> Any:
    spec = importlib.util.spec_from_file_location('plot_development_v13_tested', SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, accepted: bool) -> tuple[Any, Path]:
    module = _module()
    evidence = tmp_path / 'remote-evidence'
    development = evidence / 'campaign-v13' / 'development'
    paths = {
        'AUDIT': evidence / 'independent-development-validation-v13.json',
        'TOKENIZER_AUDIT': evidence / 'campaign-v13-development-tokenizer-audit.json',
        'SELECTION': development / 'selection.json',
        'ROWS': development / 'paired-rows.jsonl',
        'SUPERVISOR': evidence / 'campaign-v13-supervisor.json',
        'ADOPTION': evidence / 'campaign-v13' / 'adoption.json',
        'PROOF': evidence / 'campaign-v13' / 'adoption-proof.json',
        'DECODE_AUDIT': evidence / 'campaign-v13-generated-token-decode-audit-v1.json',
    }
    for name, path in paths.items():
        monkeypatch.setattr(module, name, path)
    monkeypatch.setattr(module, 'HERE', tmp_path)

    checkpoint_hash = 'c' * 64
    candidates = []
    selection_hashes = {}
    for index, step in enumerate(module.STEPS):
        candidate = {
            'step': step, 'accuracy': 1.0 - index / 100,
            'mean_gold_first_token_nll': 0.1 + index / 100,
            'checkpoint_sha256': checkpoint_hash if step == 0 else f'{index:064x}',
            'validation_errors': [],
        }
        candidates.append(candidate)
        for suffix in ('.jsonl', '.summary.json'):
            artifact = development / f'selection-step-{step:05d}{suffix}'
            _write(artifact, {'step': step, 'suffix': suffix})
            selection_hashes[artifact.name] = _sha(artifact)
    selection = {
        'step': 0, 'checkpoint':
        '/home/ubuntu/cross-family-scale72-20261003/campaign-v13/train/checkpoints/step-00000.pt',
        'checkpoint_sha256': checkpoint_hash, 'accuracy': 1.0,
        'mean_gold_first_token_nll': 0.1, 'candidates': candidates,
        'rule': 'highest development exact-answer accuracy, then lower first-token NLL, then earliest step',
    }
    _write(paths['SELECTION'], selection)
    paths['ROWS'].write_text('{}\n' * 3840)
    _write(paths['TOKENIZER_AUDIT'], {
        'validation_passed': True, 'cpu_only': True, 'campaign': 'campaign-v13',
        'case_count': 256,
    })
    superseded = 'd' * 64
    _write(paths['ADOPTION'], {
        'schema_version': 'scale72-adaptive-evaluation-adoption/v1',
        'campaign': 'campaign-v13', 'parent_campaign': 'campaign-v11',
        'protocol_amended': True, 'no_training_rerun': True,
        'evaluation_outcomes_unseen_at_freeze': True,
        'step512_original_reproduction_requirement': 'failed',
        'new_policy': 'execution-lineage-without-cross-run-bit-identity',
        'scientific_evaluation_gates_unchanged': True,
        'training_mutation_permitted': False, 'checkpoint_steps': list(module.STEPS),
        'required_evidence': {'campaign-v12/adoption-preparation-DONE.json': superseded},
    })
    report = {'frozen_state_bit_identical': True, 'all_floating_state_finite': True}
    first = {'pre_update_down_up_exact': True, 'forward_loss_ce_mse_exact': True,
             'raw_up_gradient_nonexact': True, 'post_update_up_nonexact': True}
    _write(paths['PROOF'], {
        'schema_version': 'scale72-adopted-training-proof/v1',
        'campaign': 'campaign-v13', 'adopted_parent': 'campaign-v11',
        'validation_passed': True, 'cpu_only': True, 'protocol_amended': True,
        'no_training_rerun': True, 'evaluation_outcomes_unseen_at_freeze': True,
        'failed_cross_run_step512_exact_requirement_recorded': True,
        'numeric_tolerance_substituted_for_exactness': False,
        'step0_matches_v10_all_state': True,
        'frozen_state_bit_identical_all_v11_checkpoints': True,
        'all_floating_state_finite': True, 'residual_changed_after_step0': True,
        'checkpoint_payloads_remain_in_place': True,
        'models_captures_or_evaluation_loaded': False, 'quality_or_speed_claim': False,
        'checkpoint_steps': list(module.STEPS),
        'checkpoint_sha256': {str(step): f'{step:064x}' for step in module.STEPS},
        'checkpoints': [dict(report, step=step) for step in module.STEPS],
        'first_update_evidence': {'within_A': first, 'within_B': first},
    })
    _write(paths['SUPERVISOR'], {
        'campaign': 'campaign-v13', 'source_version': 'src-v12',
        'production_source_version': 'src-v10', 'protocol_amended': True,
        'no_training_rerun': True, 'adoption_sha256': _sha(paths['ADOPTION']),
        'adoption_proof_sha256': _sha(paths['PROOF']),
    })
    target_tokenizer_hash = 'e' * 64
    _write(paths['DECODE_AUDIT'], {
        'schema_version': 'scale72-v13-generated-token-decode-audit/v1',
        'campaign': 'campaign-v13', 'validation_passed': True, 'cpu_only': True,
        'supervisor_status': 'development_rejected',
        'supervisor_status_bound': 'development_rejected',
        'checkpoint_sha256': checkpoint_hash, 'target_tokenizer_loaded_local_files_only': True,
        'generated_ids_or_tensor_payloads_transferred': False,
        'tokenizer': {
            'public_model_manifest_sha256': target_tokenizer_hash,
            'staging_done_sha256': 'f' * 64, 'target_path': '/models/qwen',
            'target_files_sha256': {'tokenizer.json': '1' * 64},
        },
        'selection_products': {
            'checkpoints': 9, 'rows_per_checkpoint': 512, 'total_rows': 4608,
            'artifact_sha256': selection_hashes,
            'all_answers_redecoded_exactly': True, 'all_correctness_recomputed': True,
            'no_terminal_eos_ids_retained': True, 'termination_trace_geometry_valid': True,
        },
        'stages': {'development': {
            'rows': 3840, 'cases': 256, 'rows_sha256': _sha(paths['ROWS']),
            'cases_sha256': '2' * 64, 'all_answers_redecoded_exactly': True,
            'all_correctness_recomputed': True, 'no_terminal_eos_ids_retained': True,
            'termination_trace_geometry_valid': True,
        }},
        'artifact_sha256': {
            'selection': _sha(paths['SELECTION']), 'development_rows': _sha(paths['ROWS']),
            'development_cases': '2' * 64, 'selected_checkpoint': checkpoint_hash,
            'config': '3' * 64,
        },
    })
    verdict_name = 'ACCEPTED.json' if accepted else 'REJECTED.json'
    verdict = development / verdict_name
    _write(verdict, {'accepted': accepted})
    _write(paths['AUDIT'], {
        'schema_version': 'independent-scale72-adaptive-development-validation/v1',
        'campaign': 'campaign-v13', 'protocol_valid': True, 'raw_rows': 3840,
        'protocol_amended': True, 'no_training_rerun': True,
        'causal_second_pass_claim': False, 'private_checkpoint_payloads_accessed': False,
        'adopted_checkpoint_count': 9, 'driver_accepted': accepted,
        'scientific_acceptance_passed': accepted, 'verdict': verdict_name,
        'checkpoint_sha256': checkpoint_hash,
        'acceptance_gates': {'all_timing_logits_finite': True},
        'selection_artifact_sha256': selection_hashes,
        'adopted_checkpoint_proof_sha256': _sha(paths['PROOF']),
        'superseded_v12_preparation_sha256': superseded,
        'artifact_sha256': {
            'verdict': _sha(verdict), 'tokenizer_audit': _sha(paths['TOKENIZER_AUDIT']),
            'selection': _sha(paths['SELECTION']), 'paired_rows': _sha(paths['ROWS']),
            'paired_cases': '2' * 64, 'config': '3' * 64,
            'supervisor_receipt': _sha(paths['SUPERVISOR']),
            'adoption': _sha(paths['ADOPTION']), 'adoption_proof': _sha(paths['PROOF']),
            'validator': _sha(module.STRICT_VALIDATOR),
        },
    })
    return module, paths['AUDIT']


@pytest.mark.parametrize('accepted', [True, False])
def test_loads_completed_adaptive_evidence(tmp_path, monkeypatch, accepted):
    module, _ = _fixture(tmp_path, monkeypatch, accepted=accepted)
    audit, _, _, rows, adoption, proof, decoded = module.load()
    assert audit['scientific_acceptance_passed'] is accepted
    assert len(rows) == 3840
    assert adoption['no_training_rerun'] is True
    assert proof['numeric_tolerance_substituted_for_exactness'] is False
    assert decoded['validation_passed'] is True


def test_rejects_decode_binding_tamper(tmp_path, monkeypatch):
    module, _ = _fixture(tmp_path, monkeypatch, accepted=False)
    decoded = json.loads(module.DECODE_AUDIT.read_text())
    decoded['stages']['development']['rows_sha256'] = '0' * 64
    _write(module.DECODE_AUDIT, decoded)
    with pytest.raises(ValueError, match='decode audit binding'):
        module.load()


def test_rejects_causal_claim(tmp_path, monkeypatch):
    module, audit_path = _fixture(tmp_path, monkeypatch, accepted=False)
    audit = json.loads(audit_path.read_text())
    audit['causal_second_pass_claim'] = True
    _write(audit_path, audit)
    with pytest.raises(ValueError, match='protocol-valid V13'):
        module.load()


def test_main_refuses_existing_output_before_evidence_read(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setattr(module, 'HERE', tmp_path)
    (tmp_path / module.OUTPUTS[0]).write_text('immutable')
    with pytest.raises(FileExistsError, match='refusing to overwrite'):
        module.main()
