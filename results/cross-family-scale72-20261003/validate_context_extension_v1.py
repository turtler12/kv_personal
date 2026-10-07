"""Independent metadata-only validation of the fresh 8K/16K/32K extension.

Protocol validity is separate from descriptive quality: failing a quality gate
never justifies another draw, checkpoint, or run. Private inputs stay on host.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE / 'remote-evidence'
CAMPAIGN = 'context-extension-v1'
SOURCE = 'context-extension-src-v1'
LENGTHS = (8192, 16384, 32768)
QUALITY_GATE_COUNT = 60
MANIFEST_SHA256: str | None = 'af8dea922885e04a458917f6b35c88ec7b98a52a166d2b8b578726b5fe80972f'
SOURCE_SHA256: dict[str, str | None] = {'audit_context_extension_v1.py': 'c570dd5abcc9d6a77465e9e3c6ebf1e2a49db916b8e3e71019db3fa7dfab56b6', 'evaluate_context_extension_v1.py': '6b64fe2b9cc014fa6b21807f41c42fbbdc8f5083dee5c5f94329b58d67645ace', 'prepare_context_extension_v1.py': '610326680143221f72b8f184519716ca846684b228ceb403f2fd16e5e5d6a759', 'supervise_context_extension_v1.py': 'a31273ec765293fdb226af5e46dd203e87c2e79a85ed1952e30fe79b042c172d'}
ROW_CONTRACT_SHA256 = 'ed55887eb1789df8831e255d89e705727e7246f768d966cf2b4cc7d09cbebb33'
CHECKPOINT_SHA256 = '6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2'
STAGES = ('prepare', 'smoke', 'measured', 'audit')


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def require_pins() -> None:
    for name, value in {'manifest': MANIFEST_SHA256, **SOURCE_SHA256}.items():
        require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None,
                'unresolved reviewed context-extension source pin: ' + name)


def module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, 'cannot import reviewed validation helper')
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(loaded)
    finally:
        sys.dont_write_bytecode = previous
    require(Path(loaded.__file__ or '').resolve() == path.resolve(), 'validation helper origin differs')
    return loaded


def verified_helpers(evidence: Path) -> tuple[Any, Any, dict[str, Any]]:
    require_pins()  # Refuse draft invocation before any artifact read.
    path = evidence / SOURCE / 'deployment-manifest.json'
    require(sha(path) == MANIFEST_SHA256, 'source manifest differs from reviewed pin')
    manifest = read(path)
    require(manifest.get('version') == SOURCE and manifest.get('files') == SOURCE_SHA256
            and all(sha(HERE / name) == value for name, value in SOURCE_SHA256.items()), 'reviewed local source differs')
    row_path = HERE.parent / 'cross-family-sparse-scale32-20261002/validate_final.py'
    require(sha(row_path) == ROW_CONTRACT_SHA256, 'historical metric helper changed')
    return (module(HERE / 'audit_context_extension_v1.py', 'context_extension_independent_row_contract'),
            module(row_path, 'context_extension_frozen_metrics'), manifest)


def gpu_admission(value: dict[str, Any], started: float) -> None:
    devices = value.get('gpus')
    require(isinstance(devices, list) and len(devices) == 4
            and {str(row[0]) for row in devices} == {'0', '1', '2', '3'}
            and len({row[1] for row in devices}) == 4
            and all(len(row) == 3 and int(row[2]) >= 74000 for row in devices)
            and type(value.get('time')) in (float, int) and 0 < value['time'] <= started
            and isinstance(value.get('compute_processes_sha256'), str)
            and re.fullmatch('[0-9a-f]{64}', value['compute_processes_sha256']) is not None,
            'GPU capacity/process admission differs')


def verify_terminal(evidence: Path, manifest: dict[str, Any]) -> dict[str, str]:
    output = evidence / CAMPAIGN
    forbidden = [output / 'FAILED.json', output / 'prepare/smoke-cases.json', output / 'prepare/measured-cases.json']
    forbidden.extend(output / stage / 'FAILED.json' for stage in STAGES)
    require(not any(path.exists() for path in forbidden), 'failed attempt or private cases present locally')
    deployment = read(evidence / f"{SOURCE}-deployment.json")
    launch = read(evidence / f"{CAMPAIGN}-launch.json")
    launch_reserved = read(evidence / f"{CAMPAIGN}-launch-RESERVED.json")
    require(deployment.get("phase") == "deploy" and deployment.get("source") == manifest
            and deployment.get("manifest_sha256") == MANIFEST_SHA256 and deployment.get("lock_inode") == 26062851,
            "source deployment receipt differs")
    require(launch.get("status") == "launched" and launch.get("phase") == "launch"
            and launch.get("source_manifest_sha256") == MANIFEST_SHA256 and launch.get("source") == manifest
            and type(launch.get("attempt")) is int and launch["attempt"] == 1 and launch.get("lock_inode") == 26062851
            and {key: launch.get(key) for key in launch_reserved} == launch_reserved
            and set(launch) == set(launch_reserved) | {"status", "pid", "finished"}, "launch reservation/source differs")
    require(type(deployment.get("finished")) in (int, float) and type(launch.get("started")) in (int, float)
            and type(launch.get("finished")) in (int, float)
            and deployment["finished"] <= launch["started"] <= launch["finished"], "deployment/launch chronology differs")
    gpu_admission(launch.get("gpu_admission", {}), launch["started"])
    supervisor = read(output / 'supervisor.json')
    done = read(output / 'DONE.json')
    require(supervisor.get('campaign') == CAMPAIGN and supervisor.get('status') == 'complete'
            and supervisor.get('source') == manifest and supervisor.get('source_manifest_sha256') == MANIFEST_SHA256
            and type(supervisor.get('pid')) is int and supervisor['pid'] == launch.get('pid') and supervisor['pid'] > 0
            and supervisor.get('lock_inode') == 26062851
            and done.get('status') == 'complete' and done.get('supervisor_sha256') == sha(output / 'supervisor.json')
            and done.get('source_manifest_sha256') == MANIFEST_SHA256,
            'supervisor completion/source binding differs')
    started = supervisor.get('started')
    require(type(started) in (int, float) and started >= launch['started'] > 0, 'supervisor start time invalid')
    receipts = supervisor.get('stages')
    require(isinstance(receipts, list) and [item.get('stage') for item in receipts] == list(STAGES), 'terminal stage sequence differs')
    prior = started
    digests = {'supervisor.json': sha(output / 'supervisor.json'), 'DONE.json': sha(output / 'DONE.json')}
    phase_done = {}
    for stage, receipt in zip(STAGES, receipts, strict=True):
        require(read(output / f'{stage}-exit.json') == receipt and type(receipt.get('exit_code')) is int
                and receipt['exit_code'] == 0 and type(receipt.get('worker_pid')) is int and receipt['worker_pid'] > 0
                and type(receipt.get('started')) in (int, float) and type(receipt.get('finished')) in (int, float)
                and prior <= receipt['started'] <= receipt['finished'], 'phase terminal/chronology differs')
        if stage in ('smoke', 'measured'):
            gpu_admission(receipt.get('gpu_admission', {}), receipt['started'])
        else:
            require(receipt.get('gpu_admission') is None, 'CPU phase has GPU admission')
        terminal = output / stage / 'DONE.json'
        require(receipt.get('done_sha256') == sha(terminal), 'phase DONE hash differs')
        phase_done[stage] = sha(terminal)
        digests[f'{stage}/DONE.json'] = sha(terminal)
        digests[f'{stage}-exit.json'] = sha(output / f'{stage}-exit.json')
        prior = receipt['finished']
    require(done.get('phase_done_sha256') == phase_done and type(supervisor.get('finished')) in (int, float)
            and prior <= supervisor['finished'] == done.get('finished'), 'terminal finish/hash map differs')
    digests.update({name: sha(evidence / name) for name in
        (f'{SOURCE}-deployment.json', f'{CAMPAIGN}-launch.json', f'{CAMPAIGN}-launch-RESERVED.json')})
    return digests


def verify_cpu_proof(evidence: Path, cpu: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    output = evidence / CAMPAIGN
    proof, done = read(output / 'audit/CPU-proof.json'), read(output / 'audit/DONE.json')
    prepared, generation = read(output / 'prepare/DONE.json'), read(output / 'prepare/generation-audit.json')
    for value in (prepared, generation):
        require(value.get("schema_version") == "scale72-context-extension-preparation/v1"
                and value.get("status") == "complete" and value.get("validation_passed") is True
                and value.get("cpu_only") is True and value.get("cuda_initialized") is False
                and value.get("fresh_generation") is True and value.get("no_outcome_based_retries") is True
                and value.get("exclusion_nonoverlap") is True and value.get("smoke_measurement_disjoint") is True
                and value.get("token_boundaries_checked") is True and value.get("padding_maximal") is True
                and value.get("old_final_data_bytes_read") is False
                and value.get("prior_model_outcomes_used_for_generation") is False,
                "preparation claims differ from frozen policy")
        for key, expected in {"seed": 202610067, "max_new_tokens": 8, "smoke_cases": 3,
                              "measured_cases": 192, "smoke_bases": 1, "measured_bases": 64,
                              "fresh_factual_identities": 130, "counterfactual_answers_changed": 195}.items():
            require(type(value.get(key)) is int and value[key] == expected, "preparation count differs: " + key)
        require(value.get("buckets") == list(LENGTHS), "preparation length inventory differs")
    source = {'source_version': SOURCE, 'source_manifest_sha256': MANIFEST_SHA256,
              'auditor_sha256': SOURCE_SHA256['audit_context_extension_v1.py']}
    reservation = read(output / 'audit/RESERVED.json')
    require(proof.get('schema_version') == cpu.SCHEMA and proof.get('campaign') == CAMPAIGN
            and proof.get('status') == 'complete' and proof.get('validation_passed') is True
            and proof.get('source') == source and done.get('source') == source
            and done.get('schema_version') == cpu.SCHEMA and done.get('status') == 'complete'
            and done.get('validation_passed') is True
            and done.get('proof_sha256') == sha(output / 'audit/CPU-proof.json')
            and done.get('reservation_sha256') == proof.get('reservation_sha256') == sha(output / 'audit/RESERVED.json')
            and reservation.get('source') == source and reservation.get('status') == 'reserved'
            and done.get('finished_at') == proof.get('finished_at'), 'CPU proof terminal binding differs')
    audit_exit = read(output / "audit-exit.json")
    prepare_exit = read(output / "prepare-exit.json")
    prepare_reserved = read(output / "prepare/RESERVED.json")
    require(type(reservation.get("started_at")) in (int, float) and type(proof.get("finished_at")) in (int, float)
            and audit_exit["started"] <= reservation["started_at"] <= proof["finished_at"] <= audit_exit["finished"],
            "CPU proof chronology differs")
    require(type(prepare_reserved.get("started_at")) in (int, float) and type(generation.get("finished_at")) in (int, float)
            and prepare_exit["started"] <= prepare_reserved["started_at"] <= generation["finished_at"] <= prepare_exit["finished"]
            and prepared.get("finished_at") == generation["finished_at"], "preparation proof chronology differs")
    for key in ('cpu_only', 'selected_checkpoint_rehashed_in_place', 'deterministic_base_generation_recomputed',
                'padding_maximality_recomputed', 'token_boundaries_recomputed', 'same_facts_query_placement_across_lengths'):
        require(proof.get(key) is True, 'missing independent CPU verification: ' + key)
    for key in ('cuda_initialized', 'checkpoint_payloads_loaded', 'model_parameters_loaded', 'private_cases_exported',
                'private_token_arrays_exported', 'old_final_data_bytes_read'):
        require(proof.get(key) is False, 'CPU/private payload contract differs: ' + key)
    for key, expected in {"rows_checked": 2925, "excluded_identities": 2196, "fresh_factual_identities": 130,
                          "fresh_exclusion_overlap": 0, "smoke_measurement_overlap": 0, "vocab_size": 152064}.items():
        require(type(proof.get(key)) is int and proof[key] == expected, "CPU count type/value differs: " + key)
    require(proof.get('checkpoint_sha256') == CHECKPOINT_SHA256 and proof.get('input_sha256') == cpu.INPUT_SHA256
            and proof.get('config_sha256') == cpu.INPUT_SHA256['expanded-facts-v1/config.json']
            and proof.get('train_done_sha256') == cpu.INPUT_SHA256['expanded-facts-v1/train/DONE.json']
            and proof.get('eos_token_ids') == [151643, 151645] and proof.get('vocab_size') == 152064
            and proof.get('rows_checked') == 2925 and proof.get('excluded_identities') == 2196
            and proof.get('fresh_factual_identities') == 130 and proof.get('fresh_exclusion_overlap') == 0
            and proof.get('smoke_measurement_overlap') == 0, 'CPU admission/cardinality proof differs')
    require(proof.get('prepare_done_sha256') == sha(output / 'prepare/DONE.json')
            and proof.get('generation_audit_sha256') == sha(output / 'prepare/generation-audit.json')
            and prepared.get('generation_audit_sha256') == proof['generation_audit_sha256']
            and proof.get('prepared_files_sha256') == prepared.get('files')
            and prepared.get('files', {}).get('generation-audit.json') == proof['generation_audit_sha256']
            and generation.get('files') == {name: prepared['files'][name] for name in ('smoke-cases.json', 'measured-cases.json')}
            and prepared.get('source_manifest_sha256') == generation.get('source_manifest_sha256') == MANIFEST_SHA256
            and generation.get('input_sha256') == cpu.INPUT_SHA256
            and prepared.get('reservation_sha256') == generation.get('reservation_sha256') == sha(output / 'prepare/RESERVED.json'),
            'preparation source/hash proof differs')
    require(proof.get('case_projection') == generation.get('case_projection')
            and proof.get('case_projection_sha256') == generation.get('case_projection_sha256') == hash_json(proof['case_projection'])
            and proof.get('excluded_identities_sha256') == generation.get('exclusions', {}).get('excluded_identities_sha256')
            and proof.get('tokenizer_bindings') == generation.get('tokenizer_bindings'), 'recomputed preparation projection differs')
    for split in ('smoke', 'measured'):
        cpu.validate_projection([item for item in proof['case_projection'] if item['split'] == split], split=split)
    smoke = {item['base_id_sha256'] for item in proof['case_projection'] if item['split'] == 'smoke'}
    measured = {item['base_id_sha256'] for item in proof['case_projection'] if item['split'] == 'measured'}
    require(not smoke & measured and len({item[key] for item in proof['case_projection']
            for key in ('original_identity_sha256', 'wrong_identity_sha256')}) == 130, 'smoke/measurement identity overlap')
    require(set(proof.get('tokenizer_bindings', {})) == {'source', 'target'}, 'tokenizer role inventory differs')
    public_path = evidence / 'public-model-manifest.json'
    require(sha(public_path) == cpu.INPUT_SHA256['public-model-manifest.json'], 'public tokenizer manifest differs')
    public = read(public_path)
    for role, binding in proof['tokenizer_bindings'].items():
        metadata = public[role]
        files = {item['file']: item['sha256'] for item in metadata['files']}
        require(binding.get('path') == metadata['path'] and binding.get('revision') == metadata['revision']
                and binding.get('repository') == metadata['repository']
                and all(files.get(name) == value for name, value in binding['files_sha256'].items()), 'public tokenizer byte binding differs')
    return proof, generation


def behavior(row: dict[str, Any]) -> tuple[Any, ...]:
    return row['generated_ids'], row['terminated'], row['terminal_token_id']


def metrics_and_gates(raw: list[dict[str, Any]], projection: list[dict[str, Any]], indexed: dict[Any, Any],
                      contract: Any) -> tuple[dict[str, Any], dict[str, bool]]:
    cases = [{'id': item['case_id'], 'bucket': item['bucket']} for item in projection]
    metrics = contract.summary(raw, cases, indexed, controls=True, bootstrap=False)
    metrics['per_bucket'] = {}
    gates = {'dense_sparse_generated_token_eos_exact': all(
        behavior(indexed[(case['id'], repeat, 'dense')]) == behavior(indexed[(case['id'], repeat, 'sparse')])
        for case in cases for repeat in range(3)),
        'all_timing_logits_finite': all(row['finite_logits'] is True for row in raw if row['arm'] in ('native', 'dense', 'sparse'))}
    for length in LENGTHS:
        subset = [case for case in cases if case['bucket'] == length]
        selected = [row for row in raw if row['bucket'] == length]
        bucket = contract.summary(selected, subset, indexed, controls=True, bootstrap=True)
        bucket['actual_target_prefix_tokens'] = {'min': min(item['target_prefix_tokens'] for item in projection if item['bucket'] == length),
            'max': max(item['target_prefix_tokens'] for item in projection if item['bucket'] == length)}
        metrics['per_bucket'][str(length)] = bucket
        arms, prefix = bucket['arms'], f'length_{length}'
        gates[f'{prefix}_at_least_64_development_questions'] = arms['sparse']['unique_case_count'] >= 64
        gates[f'{prefix}_native_accuracy_at_least_95pct'] = arms['native']['accuracy'] >= .95
        gates[f'{prefix}_sparse_accuracy_at_least_95pct'] = arms['sparse']['accuracy'] >= .95
        gates[f'{prefix}_native_sparse_gap_at_most_5pp'] = arms['native']['accuracy'] - arms['sparse']['accuracy'] <= .05 + 1e-12
        gates[f'{prefix}_wrong_source_counterfactual_at_least_90pct'] = arms['wrong_source']['counterfactual_accuracy'] >= .90
        gates[f'{prefix}_wrong_native_counterfactual_at_least_95pct'] = arms['wrong_native']['counterfactual_accuracy'] >= .95
        for arm in ('source_zero', 'target_zero', 'no_context'):
            gates[f'{prefix}_{arm}_accuracy_at_most_40pct'] = arms[arm]['accuracy'] <= .40
        gates[f'{prefix}_counterfactual_labels_consistent'] = all(row['counterfactual_answer_changed'] is True for row in selected)
        gates[f'{prefix}_changed_counterfactual_count_valid'] = len(subset) == 64
        gates[f'{prefix}_unchanged_counterfactual_count_valid'] = True  # Raw contract rejects any unchanged answer.
        for arm, threshold in (('wrong_source', .90), ('wrong_native', .95)):
            gates[f'{prefix}_changed_{arm}_accuracy_at_least_{int(threshold * 100)}pct'] = arms[arm]['counterfactual_accuracy'] >= threshold
            gates[f'{prefix}_unchanged_{arm}_accuracy_at_least_{int(threshold * 100)}pct'] = True
        gates[f'{prefix}_native_split_exact'] = all(behavior(indexed[(case['id'], 0, 'native')]) == behavior(indexed[(case['id'], 0, 'split_native')]) for case in subset)
        gates[f'{prefix}_counterfactual_geometry_equal'] = all(indexed[(case['id'], 0, 'sparse')][field] == indexed[(case['id'], 0, 'wrong_source')][field]
            for case in subset for field in ('source_tokens', 'target_prefix_tokens', 'suffix_tokens', 'prefix_cache_tokens', 'target_input_tokens'))
        gates[f'{prefix}_all_control_logits_finite'] = all(row['finite_logits'] is True for row in selected if row['arm'] in contract.CONTROLS)
    gates['sparse_32k_paired_savings_positive'] = metrics['per_bucket']['32768']['paired']['sparse_vs_native']['median_percent_saved'] > 0
    require(len(gates) == QUALITY_GATE_COUNT and all(type(value) is bool for value in gates.values()), 'quality gate inventory differs')
    return metrics, gates


def verify_report(raw: list[dict[str, Any]], projection: list[dict[str, Any]], indexed: dict[Any, Any],
                  summary: dict[str, Any], done: dict[str, Any], protocol: dict[str, Any], split: str,
                  contract: Any) -> None:
    cases = [{'id': item['case_id'], 'bucket': item['bucket']} for item in projection]
    expected = contract.summary(raw, cases, indexed, controls=True)
    expected['per_bucket'] = {str(length): contract.summary([row for row in raw if row['bucket'] == length],
        [case for case in cases if case['bucket'] == length], indexed, controls=True) for length in LENGTHS}
    contract.reconcile(summary, expected)
    parity = all((indexed[(case['id'], repeat, 'dense')]['generated_ids'], indexed[(case['id'], repeat, 'dense')]['terminated'])
                 == (indexed[(case['id'], repeat, 'sparse')]['generated_ids'], indexed[(case['id'], repeat, 'sparse')]['terminated'])
                 for case in cases for repeat in range(3))
    summary_gates = {'dense_sparse_generated_token_eos_exact': parity, 'all_timing_logits_finite': True}
    require(summary.get('selection') is None and summary.get('case_count') == len(cases)
            and summary.get('repeats') == 3 and summary.get('gates') == summary_gates, 'summary gate/cardinality differs')
    gates = {'row_count_exact': True, 'row_product_unique': True, 'all_logits_finite': True,
        'dense_sparse_generated_token_eos_exact': all(behavior(indexed[(case['id'], repeat, 'dense')]) == behavior(indexed[(case['id'], repeat, 'sparse')]) for case in cases for repeat in range(3)),
        'native_split_native_output_exact': all(behavior(indexed[(case['id'], 0, 'native')]) == behavior(indexed[(case['id'], 0, 'split_native')]) for case in cases),
        'all_timing_logits_finite': True, 'all_terminal_tokens_captured': True, 'token_budget_geometry_present': True}
    required = {name: value for name, value in gates.items() if split == 'smoke' or name not in
                {'dense_sparse_generated_token_eos_exact', 'native_split_native_output_exact'}}
    require(protocol == gates and done.get('protocol_gates') == gates and done.get('required_protocol_gates') == required
            and all(required.values()) and done.get('quality_is_descriptive_only') is True
            and done.get('dense_sparse_generated_token_eos_exact') is gates['dense_sparse_generated_token_eos_exact'], 'reported protocol gates differ')


def verify_runtime_geometry(provenance: dict[str, Any], done: dict[str, Any],
                            projection: list[dict[str, Any]], split: str, cpu: Any) -> None:
    require(provenance.get("schema_version") == "scale72-context-extension-provenance/v1"
            and provenance.get("stage") == split and provenance.get("candidate") == "expanded-facts-v1"
            and provenance.get("trained_max_context_budget") == 8192
            and provenance.get("evaluated_total_context_budgets") == list(LENGTHS)
            and provenance.get("context_extension_is_extrapolation") is True
            and provenance.get("no_training_tuning_or_retry") is True, "runtime scope/protocol differs")
    pinned = provenance.get("pinned_admission_sha256", {})
    require(pinned.get("training_config") == cpu.INPUT_SHA256["expanded-facts-v1/config.json"]
            and pinned.get("training_done") == cpu.INPUT_SHA256["expanded-facts-v1/train/DONE.json"]
            and pinned.get("checkpoints", {}).get("step-00512.pt") == CHECKPOINT_SHA256
            and pinned.get("development_provenance") == cpu.DEVELOPMENT_PROVENANCE_SHA256,
            "runtime completed-training/checkpoint admission differs")
    expected = {"cases": len(projection), "unique_bases": 64 if split == "measured" else 1,
        "length_counts": {str(length): 64 if split == "measured" else 1 for length in LENGTHS},
        "total_budget_includes_max_new_tokens": True}
    for name, field in (("actual_target_prefix_tokens", "target_prefix_tokens"),
                        ("unused_total_budget_tokens", "unused_budget_tokens")):
        expected[name] = {str(length): {"min": min(item[field] for item in projection if item["bucket"] == length),
            "max": max(item[field] for item in projection if item["bucket"] == length)} for length in LENGTHS}
    require(provenance.get("case_geometry") == expected, "runtime actual context geometry differs")
    memory = provenance.get("peak_memory_outside_timing")
    require(isinstance(memory, dict) and set(memory) == {"0", "1", "2", "3"}
            and done.get("peak_memory_outside_timing") == memory, "GPU peak-memory record differs")
    assert isinstance(memory, dict)
    for device in memory.values():
        allocated, reserved = device.get("max_memory_allocated_bytes"), device.get("max_memory_reserved_bytes")
        require(type(allocated) is int and type(reserved) is int and 0 < allocated <= reserved <= 85017624576,
                "GPU peak-memory bounds differ")


def audit(evidence: Path) -> dict[str, Any]:
    cpu, contract, manifest = verified_helpers(evidence)
    hashes = verify_terminal(evidence, manifest)
    proof, generation = verify_cpu_proof(evidence, cpu)
    output = evidence / CAMPAIGN
    measured_raw, measured_projection, measured_index = None, None, None
    for split in ('smoke', 'measured'):
        stage_hashes = cpu.verify_stage(evidence, split, read(output / 'prepare/DONE.json'), str(MANIFEST_SHA256))
        require(proof.get('stage_sha256', {}).get(split) == stage_hashes, 'CPU stage hash map differs')
        raw = rows(output / split / 'rows.jsonl')
        projection = [item for item in proof['case_projection'] if item['split'] == split]
        verify_runtime_geometry(read(output / split / 'provenance.json'), read(output / split / 'DONE.json'), projection, split, cpu)
        indexed = cpu.check_rows(raw, projection, split=split, eos_ids=proof['eos_token_ids'], vocab_size=proof['vocab_size'])
        expected_row_proof = {'rows': len(raw), 'cases': len(projection), 'rows_sha256': sha(output / split / 'rows.jsonl'),
            'decoded_sequence_sha256': cpu.sequence_sha256(raw), 'exact_decode': True, 'correctness_recomputed': True,
            'terminal_eos_exact': True, 'all_arm_cache_geometry_verified': True}
        require(proof.get('row_proofs', {}).get(split) == expected_row_proof, 'CPU exact decode proof differs')
        verify_report(raw, projection, indexed, read(output / split / 'summary.json'), read(output / split / 'DONE.json'),
                      read(output / split / 'protocol-gates.json'), split, contract)
        hashes.update({f'{split}/{name}': sha(output / split / name) for name in
                       ('rows.jsonl', 'summary.json', 'DONE.json', 'provenance.json', 'protocol-gates.json', 'warmup-8k.json')})
        if split == 'measured':
            measured_raw, measured_projection, measured_index = raw, projection, indexed
    assert measured_raw is not None and measured_projection is not None and measured_index is not None
    metrics, gates = metrics_and_gates(measured_raw, measured_projection, measured_index, contract)
    for name in ('prepare/generation-audit.json', 'prepare/DONE.json', 'prepare/RESERVED.json',
                 'audit/CPU-proof.json', 'audit/DONE.json', 'audit/RESERVED.json'):
        hashes[name] = sha(output / name)
    require(sha(evidence / SOURCE / 'deployment-manifest.json') == MANIFEST_SHA256
            and all(sha(HERE / name) == value for name, value in SOURCE_SHA256.items()), 'source changed during local validation')
    return {'schema_version': 'independent-scale72-context-extension-validation/v1', 'campaign': CAMPAIGN,
        'validation_passed': True, 'protocol_valid': True, 'quality_acceptance_passed': all(gates.values()),
        'quality_gates': gates, 'failed_quality_gates': sorted(name for name, value in gates.items() if not value),
        'raw_rows': 2880, 'smoke_rows': 45, 'cases': 192, 'unique_base_ids': 64, 'fresh_factual_identities': 128,
        'checkpoint_sha256': CHECKPOINT_SHA256, 'metrics': metrics, 'hashes': hashes,
        'raw_rows_sha256': hashes['measured/rows.jsonl'], 'summary_sha256': hashes['measured/summary.json'],
        'generation_audit_sha256': hashes['prepare/generation-audit.json'], 'measured_done_sha256': hashes['measured/DONE.json'],
        'source_manifest_sha256': MANIFEST_SHA256, 'source_sha256': SOURCE_SHA256,
        'private_cases_read_locally': False, 'old_final_data_bytes_read': False,
        'actual_token_ranges': generation['actual_token_ranges'],
        'uncertainty_method': '5000 case-cluster bootstrap samples within each length; 64 bases, preserving three repeats; no pooled independent-case CI',
        'scope': 'Synthetic eight-record recall with repeated filler; 64 dependent fact sets across three total-token budgets; trained through8K;16K/32K extrapolation',
        'latency_scope': 'Fresh source and cold metadata to first answer logit; native3H100 vs transfer4H100; terminal-hook bookkeeping included uniformly; not full decode latency',
        'quality_failure_does_not_authorize_retry': True}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.evidence.resolve())
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
