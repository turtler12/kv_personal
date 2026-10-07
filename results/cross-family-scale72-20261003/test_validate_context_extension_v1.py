"""Independent 60-gate and source/terminal/proof mutation coverage."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

import audit_context_extension_v1 as cpu
import test_audit_context_extension_v1 as fixtures
import validate_context_extension_v1 as validator


def contract() -> Any:
    path = validator.HERE.parent / 'cross-family-sparse-scale32-20261002/validate_final.py'
    assert validator.sha(path) == validator.ROW_CONTRACT_SHA256
    return validator.module(path, 'context_extension_test_metrics')


def validated() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[Any, Any]]:
    raw, projection = fixtures.rows_fixture()
    index = cpu.check_rows(raw, projection, split='measured', eos_ids=[99], vocab_size=100)
    return raw, projection, index


def test_sixty_frozen_analogous_gates_and_correct_case_cluster_counts() -> None:
    raw, projection, index = validated()
    legacy = contract()
    lengths_before, checkpoint_before = legacy.LENGTHS, legacy.CHECKPOINT
    metrics, gates = validator.metrics_and_gates(raw, projection, index, legacy)
    assert len(gates) == 60 and all(type(value) is bool for value in gates.values())
    assert all(gates.values()) and gates['sparse_32k_paired_savings_positive'] is True
    assert 'sparse_8k_paired_savings_positive' not in gates
    assert 'case_cluster_95pct_ci_percent_saved' not in metrics['paired']['sparse_vs_native']
    for bucket in metrics['per_bucket'].values():
        assert bucket['arms']['sparse']['unique_case_count'] == 64
        assert bucket['arms']['sparse']['timing_observation_count'] == 192
        assert bucket['paired']['sparse_vs_native']['pair_count'] == 192
        assert bucket['paired']['sparse_vs_native']['case_cluster_95pct_ci_percent_saved'] == [50.0, 50.0]
    assert legacy.LENGTHS == lengths_before and legacy.CHECKPOINT == checkpoint_before


def test_largest_length_only_speed_gate_does_not_require_quality_passing() -> None:
    raw, projection, _ = validated()
    for row in raw:
        if row['arm'] == 'sparse' and row['bucket'] == 8192:
            row['total_first_logit_ms'] = 200.0
        if row['arm'] == 'sparse' and row['bucket'] == 32768:
            row.update(answer='blue', generated_ids=[2], generated_tokens=[2],
                generated_ids_with_terminal=[2, 99], correct=False, counterfactual_correct=True)
    index = cpu.check_rows(raw, projection, split='measured', eos_ids=[99], vocab_size=100)
    metrics, gates = validator.metrics_and_gates(raw, projection, index, contract())
    assert gates['sparse_32k_paired_savings_positive'] is True
    assert gates['length_32768_sparse_accuracy_at_least_95pct'] is False
    assert gates['dense_sparse_generated_token_eos_exact'] is False
    assert metrics['per_bucket']['8192']['paired']['sparse_vs_native']['median_percent_saved'] < 0
    for row in raw:
        if row['arm'] == 'sparse' and row['bucket'] == 32768:
            row['total_first_logit_ms'] = 200.0
    _, failed = validator.metrics_and_gates(raw, projection, index, contract())
    assert failed['sparse_32k_paired_savings_positive'] is False


def test_terminal_eos_parity_is_stricter_than_saved_non_eos_ids() -> None:
    raw, projection, index = validated()
    target = next(row for row in raw if row['arm'] == 'dense')
    target['terminal_token_id'] = 98
    _, gates = validator.metrics_and_gates(raw, projection, index, contract())
    assert gates['dense_sparse_generated_token_eos_exact'] is False


def report_fixture(split: str) -> tuple[Any, ...]:
    raw, projection = fixtures.rows_fixture(split)
    index = cpu.check_rows(raw, projection, split=split, eos_ids=[99], vocab_size=100)
    legacy = contract()
    cases = [{'id': item['case_id'], 'bucket': item['bucket']} for item in projection]
    summary = legacy.summary(raw, cases, index, controls=True)
    summary['per_bucket'] = {str(length): legacy.summary([row for row in raw if row['bucket'] == length],
        [case for case in cases if case['bucket'] == length], index, controls=True) for length in validator.LENGTHS}
    summary.update(selection=None, case_count=len(cases), repeats=3,
        gates={'dense_sparse_generated_token_eos_exact': True, 'all_timing_logits_finite': True})
    protocol = dict.fromkeys(('row_count_exact', 'row_product_unique', 'all_logits_finite',
        'dense_sparse_generated_token_eos_exact', 'native_split_native_output_exact', 'all_timing_logits_finite',
        'all_terminal_tokens_captured', 'token_budget_geometry_present'), True)
    required = {key: value for key, value in protocol.items() if split == 'smoke' or key not in
                ('dense_sparse_generated_token_eos_exact', 'native_split_native_output_exact')}
    done = {'protocol_gates': protocol, 'required_protocol_gates': required,
        'quality_is_descriptive_only': True, 'dense_sparse_generated_token_eos_exact': True}
    return raw, projection, index, summary, done, protocol, legacy


def test_report_reconciliation_and_measured_parity_failure_is_descriptive() -> None:
    args = report_fixture('measured')
    raw, projection, index, summary, done, protocol, legacy = args
    validator.verify_report(raw, projection, index, summary, done, protocol, 'measured', legacy)
    # An actual EOS disagreement does not change the predecessor non-EOS summary gate.
    next(row for row in raw if row['arm'] == 'dense')['terminal_token_id'] = 98
    protocol['dense_sparse_generated_token_eos_exact'] = False
    done['dense_sparse_generated_token_eos_exact'] = False
    validator.verify_report(raw, projection, index, summary, done, protocol, 'measured', legacy)
    summary['arms']['sparse']['accuracy'] = 0.0
    with pytest.raises(ValueError):
        validator.verify_report(raw, projection, index, summary, done, protocol, 'measured', legacy)


def test_smoke_parity_failure_is_terminal() -> None:
    raw, projection, index, summary, done, protocol, legacy = report_fixture('smoke')
    next(row for row in raw if row['arm'] == 'dense')['terminal_token_id'] = 98
    protocol['dense_sparse_generated_token_eos_exact'] = False
    done['dense_sparse_generated_token_eos_exact'] = False
    with pytest.raises(ValueError, match='protocol gates'):
        validator.verify_report(raw, projection, index, summary, done, protocol, 'smoke', legacy)


def test_missing_pin_fails_before_any_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validator, 'MANIFEST_SHA256', None)
    monkeypatch.setattr(validator, 'read', lambda *_args: pytest.fail('must refuse before artifact read'))
    with pytest.raises(ValueError, match='unresolved'):
        validator.audit(tmp_path)


def test_reviewed_manifest_binds_actual_four_local_sources(tmp_path: Path) -> None:
    folder = tmp_path / validator.SOURCE
    folder.mkdir()
    manifest = validator.HERE / 'deployment-manifest-context-extension-v1.json'
    (folder / 'deployment-manifest.json').write_bytes(manifest.read_bytes())
    helper, legacy, binding = validator.verified_helpers(tmp_path)
    assert helper.CHECKPOINT_SHA256 == validator.CHECKPOINT_SHA256
    assert set(binding['files']) == set(validator.SOURCE_SHA256)
    assert legacy.LENGTHS == (1024, 2048, 4096, 8192)
    (folder / 'deployment-manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest differs'):
        validator.verified_helpers(tmp_path)


@pytest.mark.parametrize('fault', ['index', 'uuid', 'free', 'time', 'process_digest'])
def test_gpu_admission_mutations(fault: str) -> None:
    value = {'gpus': [[str(index), f'GPU-{index}', '81000'] for index in range(4)],
             'time': 10.0, 'compute_processes_sha256': 'a' * 64}
    validator.gpu_admission(value, 11.0)
    broken = copy.deepcopy(value)
    if fault == 'index':
        broken['gpus'][0][0] = '4'
    elif fault == 'uuid':
        broken['gpus'][0][1] = 'GPU-1'
    elif fault == 'free':
        broken['gpus'][0][2] = '73999'
    elif fault == 'time':
        broken['time'] = 12.0
    else:
        broken['compute_processes_sha256'] = ''
    with pytest.raises(ValueError):
        validator.gpu_admission(broken, 11.0)


def write(path: Path, value: Any) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def complete_fixture(evidence: Path) -> None:
    """Safe metadata only: deliberately never create private case arrays."""
    import json

    output = evidence / validator.CAMPAIGN
    source = {'source_version': validator.SOURCE, 'source_manifest_sha256': validator.MANIFEST_SHA256,
        'auditor_sha256': validator.SOURCE_SHA256['audit_context_extension_v1.py']}
    manifest = {'version': validator.SOURCE, 'files': validator.SOURCE_SHA256}
    folder = evidence / validator.SOURCE
    folder.mkdir()
    (folder / 'deployment-manifest.json').write_bytes((validator.HERE / 'deployment-manifest-context-extension-v1.json').read_bytes())
    for relative in ('public-model-manifest.json', 'expanded-facts-evaluation-v1/provenance.json'):
        path = evidence / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((validator.DEFAULT_EVIDENCE / relative).read_bytes())
    public = validator.read(evidence / 'public-model-manifest.json')
    bindings = {}
    for role, metadata in public.items():
        bindings[role] = {'path': metadata['path'], 'repository': metadata['repository'], 'revision': metadata['revision'],
            'max_position_embeddings': 131072 if role == 'source' else 32768,
            'files_sha256': {item['file']: item['sha256'] for item in metadata['files']
                if item['file'] in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
                                    'special_tokens_map.json', 'merges.txt', 'vocab.json')}}
    projection = fixtures.projection('smoke') + fixtures.projection('measured')
    write(output / 'prepare/RESERVED.json', {'source_manifest_sha256': validator.MANIFEST_SHA256, 'started_at': 10.1})
    private_files = {'smoke-cases.json': 'a' * 64, 'measured-cases.json': 'b' * 64}
    generation = {'schema_version': 'scale72-context-extension-preparation/v1', 'status': 'complete',
        'validation_passed': True, 'cpu_only': True, 'cuda_initialized': False, 'fresh_generation': True, 'finished_at': 10.9,
        'no_outcome_based_retries': True, 'exclusion_nonoverlap': True, 'smoke_measurement_disjoint': True,
        'token_boundaries_checked': True, 'padding_maximal': True, 'old_final_data_bytes_read': False,
        'prior_model_outcomes_used_for_generation': False, 'seed': 202610067, 'max_new_tokens': 8,
        'smoke_cases': 3, 'measured_cases': 192, 'smoke_bases': 1, 'measured_bases': 64,
        'fresh_factual_identities': 130, 'counterfactual_answers_changed': 195, 'buckets': list(validator.LENGTHS),
        'files': private_files, 'source_manifest_sha256': validator.MANIFEST_SHA256, 'input_sha256': cpu.INPUT_SHA256,
        'reservation_sha256': validator.sha(output / 'prepare/RESERVED.json'), 'case_projection': projection,
        'case_projection_sha256': validator.hash_json(projection), 'exclusions': {'excluded_identities_sha256': 'e' * 64},
        'tokenizer_bindings': bindings, 'actual_token_ranges': {}}
    write(output / 'prepare/generation-audit.json', generation)
    prepared = {**generation, 'files': {**private_files, 'generation-audit.json': validator.sha(output / 'prepare/generation-audit.json')},
        'generation_audit_sha256': validator.sha(output / 'prepare/generation-audit.json')}
    prepared.pop('case_projection')
    write(output / 'prepare/DONE.json', prepared)
    development = validator.read(evidence / 'expanded-facts-evaluation-v1/provenance.json')
    placement = development['placement']
    for device in placement['cuda_devices']:
        device.pop('free_bytes', None)
    receipts = []
    row_proofs = {}
    for stage_index, split in enumerate(validator.STAGES):
        if split in ('smoke', 'measured'):
            raw, projected, index, summary, partial_done, protocol, _ = report_fixture(split)
            for row in raw:
                row['terminal_token_id'] = 151645
                row['eos_token_ids'] = [151643, 151645]
                row['generated_ids_with_terminal'][-1] = 151645
            directory = output / split
            directory.mkdir()
            (directory / 'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in raw))
            write(directory / 'summary.json', summary)
            write(directory / 'protocol-gates.json', protocol)
            write(directory / 'warmup-8k.json', {})
            geometry = {'cases': len(projected), 'unique_bases': 64 if split == 'measured' else 1,
                'length_counts': {str(length): 64 if split == 'measured' else 1 for length in validator.LENGTHS},
                'total_budget_includes_max_new_tokens': True}
            for key, field in (('actual_target_prefix_tokens', 'target_prefix_tokens'), ('unused_total_budget_tokens', 'unused_budget_tokens')):
                geometry[key] = {str(length): {'min': min(item[field] for item in projected if item['bucket'] == length),
                    'max': max(item[field] for item in projected if item['bucket'] == length)} for length in validator.LENGTHS}
            memory = {str(index): {'max_memory_allocated_bytes': 1000, 'max_memory_reserved_bytes': 2000} for index in range(4)}
            provenance = {'schema_version': 'scale72-context-extension-provenance/v1', 'stage': split,
                'candidate': 'expanded-facts-v1', 'selected_step': 512, 'selected_checkpoint_sha256': validator.CHECKPOINT_SHA256,
                'preparation': {'prepare_done_sha256': validator.sha(output / 'prepare/DONE.json'),
                    'generation_audit_sha256': prepared['generation_audit_sha256'], 'prepared_case_sha256': private_files[f'{split}-cases.json'],
                    'preparation_source_manifest_sha256': validator.MANIFEST_SHA256},
                'fresh_source_prefill': True, 'cold_metadata': True, 'native_receiver_h100s': 3, 'transfer_total_h100s': 4,
                'latency_endpoint': 'first-logit', 'old_final_cases_read': False,
                'context_runtime': {'source_max_position_embeddings': 131072, 'target_max_position_embeddings': 32768,
                    'target_rope_scaling': None, 'source_attention_implementation': 'sdpa', 'target_attention_implementation': 'sdpa'},
                'optimized_runtime_policy': {name: {'precision': 'bf16_folded', 'cache_builder': 'batched',
                    'layer_chunk_size': 8, 'alignment_mode': name} for name in ('dense', 'sparse')},
                'placement': placement, 'numerical_policy': development['numerical_policy'], 'model_dtype': {'source': 'bfloat16', 'target': 'bfloat16'},
                'trained_max_context_budget': 8192, 'evaluated_total_context_budgets': list(validator.LENGTHS),
                'context_extension_is_extrapolation': True, 'no_training_tuning_or_retry': True,
                'pinned_admission_sha256': {'training_config': cpu.INPUT_SHA256['expanded-facts-v1/config.json'],
                    'training_done': cpu.INPUT_SHA256['expanded-facts-v1/train/DONE.json'],
                    'checkpoints': {'step-00512.pt': validator.CHECKPOINT_SHA256},
                    'development_provenance': cpu.DEVELOPMENT_PROVENANCE_SHA256},
                'case_geometry': geometry, 'peak_memory_outside_timing': memory}
            write(directory / 'provenance.json', provenance)
            artifacts = {key: validator.sha(directory / name) for key, name in {'rows': 'rows.jsonl', 'summary': 'summary.json',
                'protocol_gates': 'protocol-gates.json', 'provenance': 'provenance.json', 'warmup': 'warmup-8k.json'}.items()}
            write(directory / 'DONE.json', {**partial_done, 'schema_version': 'scale72-context-extension-stage/v1',
                'status': 'complete', 'stage': f'context_extension_{split}', 'protocol_passed': True,
                'checkpoint_sha256': validator.CHECKPOINT_SHA256, 'raw_rows': len(raw), 'cases': len(projected),
                'artifact_sha256': artifacts, 'peak_memory_outside_timing': memory})
            row_proofs[split] = {'rows': len(raw), 'cases': len(projected), 'rows_sha256': artifacts['rows'],
                'decoded_sequence_sha256': cpu.sequence_sha256(raw), 'exact_decode': True, 'correctness_recomputed': True,
                'terminal_eos_exact': True, 'all_arm_cache_geometry_verified': True}
        elif split == 'audit':
            write(output / 'audit/RESERVED.json', {'source': source, 'status': 'reserved', 'started_at': 16.1})
            stages = {name: cpu.verify_stage(evidence, name, prepared, str(validator.MANIFEST_SHA256)) for name in ('smoke', 'measured')}
            proof = {'schema_version': cpu.SCHEMA, 'campaign': validator.CAMPAIGN, 'status': 'complete', 'validation_passed': True,
                'source': source, 'reservation_sha256': validator.sha(output / 'audit/RESERVED.json'), 'finished_at': 16.9,
                'cpu_only': True, 'selected_checkpoint_rehashed_in_place': True, 'deterministic_base_generation_recomputed': True,
                'padding_maximality_recomputed': True, 'token_boundaries_recomputed': True, 'same_facts_query_placement_across_lengths': True,
                'cuda_initialized': False, 'checkpoint_payloads_loaded': False, 'model_parameters_loaded': False,
                'private_cases_exported': False, 'private_token_arrays_exported': False, 'old_final_data_bytes_read': False,
                'checkpoint_sha256': validator.CHECKPOINT_SHA256, 'input_sha256': cpu.INPUT_SHA256,
                'config_sha256': cpu.INPUT_SHA256['expanded-facts-v1/config.json'], 'train_done_sha256': cpu.INPUT_SHA256['expanded-facts-v1/train/DONE.json'],
                'eos_token_ids': [151643, 151645], 'vocab_size': 152064, 'rows_checked': 2925, 'excluded_identities': 2196,
                'fresh_factual_identities': 130, 'fresh_exclusion_overlap': 0, 'smoke_measurement_overlap': 0,
                'prepare_done_sha256': validator.sha(output / 'prepare/DONE.json'), 'generation_audit_sha256': prepared['generation_audit_sha256'],
                'prepared_files_sha256': prepared['files'], 'case_projection': projection, 'case_projection_sha256': validator.hash_json(projection),
                'excluded_identities_sha256': 'e' * 64, 'tokenizer_bindings': bindings, 'stage_sha256': stages, 'row_proofs': row_proofs}
            write(output / 'audit/CPU-proof.json', proof)
            write(output / 'audit/DONE.json', {'schema_version': cpu.SCHEMA, 'status': 'complete', 'validation_passed': True,
                'source': source, 'reservation_sha256': proof['reservation_sha256'], 'proof_sha256': validator.sha(output / 'audit/CPU-proof.json'),
                'finished_at': proof['finished_at']})
        receipt = {'stage': split, 'worker_pid': 101 + stage_index, 'exit_code': 0,
            'started': 10.0 + stage_index * 2, 'finished': 11.0 + stage_index * 2,
            'done_sha256': validator.sha(output / split / 'DONE.json'), 'gpu_admission': None}
        if split in ('smoke', 'measured'):
            receipt['gpu_admission'] = {'time': receipt['started'] - .1,
                'gpus': [[str(index), f'GPU-{index}', '81000'] for index in range(4)], 'compute_processes_sha256': 'a' * 64}
        write(output / f'{split}-exit.json', receipt)
        receipts.append(receipt)
    launch_reserved = {'phase': 'launch', 'started': 8.0, 'source': manifest, 'source_manifest_sha256': validator.MANIFEST_SHA256,
        'gpu_admission': {'time': 7.9, 'gpus': [[str(index), f'GPU-{index}', '81000'] for index in range(4)],
            'compute_processes_sha256': 'a' * 64}, 'lock_inode': 26062851, 'attempt': 1}
    write(evidence / f'{validator.CAMPAIGN}-launch-RESERVED.json', launch_reserved)
    write(evidence / f'{validator.CAMPAIGN}-launch.json', {**launch_reserved, 'status': 'launched', 'pid': 100, 'finished': 8.1})
    write(evidence / f'{validator.SOURCE}-deployment.json', {'phase': 'deploy', 'source': manifest,
        'manifest_sha256': validator.MANIFEST_SHA256, 'lock_inode': 26062851, 'finished': 7.0})
    supervisor = {'campaign': validator.CAMPAIGN, 'status': 'complete', 'source': manifest,
        'source_manifest_sha256': validator.MANIFEST_SHA256, 'pid': 100, 'lock_inode': 26062851,
        'started': 9.0, 'finished': 18.0, 'stages': receipts}
    write(output / 'supervisor.json', supervisor)
    write(output / 'DONE.json', {'status': 'complete', 'finished': 18.0, 'supervisor_sha256': validator.sha(output / 'supervisor.json'),
        'source_manifest_sha256': validator.MANIFEST_SHA256,
        'phase_done_sha256': {stage: validator.sha(output / stage / 'DONE.json') for stage in validator.STAGES}})


def test_complete_safe_metadata_chain_reproduces_without_any_private_inputs(tmp_path: Path) -> None:
    complete_fixture(tmp_path)
    result = validator.audit(tmp_path)
    assert result['protocol_valid'] is True and result['quality_acceptance_passed'] is True
    assert len(result['quality_gates']) == 60 and result['raw_rows'] == 2880
    assert result['private_cases_read_locally'] is False
    assert not list(tmp_path.rglob('*-cases.json'))
    assert result == validator.audit(tmp_path)


@pytest.mark.parametrize('fault', ['missing_audit_done', 'row_tamper', 'proof_tamper', 'bad_manifest',
    'private_cases', 'false_exit', 'phase_reorder', 'clock_reverse', 'lost_smoke_admission', 'checkpoint', 'model_placement'])
def test_completed_chain_mutations_fail_closed(tmp_path: Path, fault: str) -> None:
    complete_fixture(tmp_path)
    root = tmp_path / validator.CAMPAIGN
    if fault == 'missing_audit_done':
        (root / 'audit/DONE.json').unlink()
    elif fault == 'row_tamper':
        with (root / 'measured/rows.jsonl').open('a') as stream:
            stream.write('{}\n')
    elif fault == 'proof_tamper':
        proof = validator.read(root / 'audit/CPU-proof.json')
        proof['rows_checked'] = 1
        write(root / 'audit/CPU-proof.json', proof)
    elif fault == 'bad_manifest':
        write(tmp_path / validator.SOURCE / 'deployment-manifest.json', {})
    elif fault == 'private_cases':
        write(root / 'prepare/measured-cases.json', [])
    elif fault in ('checkpoint', 'model_placement'):
        path = root / 'measured/provenance.json'
        value = validator.read(path)
        if fault == 'checkpoint':
            value['selected_checkpoint_sha256'] = '0' * 64
        else:
            value['placement']['target_layer_devices'][0] = 'cuda:0'
        write(path, value)
    else:
        supervisor = validator.read(root / 'supervisor.json')
        if fault == 'false_exit':
            supervisor['stages'][0]['exit_code'] = False
        elif fault == 'phase_reorder':
            supervisor['stages'].reverse()
        elif fault == 'clock_reverse':
            supervisor['stages'][1]['started'] = 1.0
        else:
            supervisor['stages'][1]['gpu_admission'] = None
        write(root / 'supervisor.json', supervisor)
    with pytest.raises((ValueError, FileNotFoundError)):
        validator.audit(tmp_path)
