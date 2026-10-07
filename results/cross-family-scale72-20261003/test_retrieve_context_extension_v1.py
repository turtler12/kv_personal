"""Completed-only metadata graph and immutable context evidence retrieval."""
from __future__ import annotations

import base64
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('tested_context_retriever', HERE / 'retrieve_context_extension_v1.py')
assert SPEC is not None and SPEC.loader is not None
retrieve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(retrieve)


def encode(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def artifacts() -> tuple[dict[str, Any], str]:
    """Representative source/phase graph; no private input cases are created."""
    docs: dict[str, Any] = {}
    root = retrieve.OUTPUT
    source = retrieve.SOURCE
    manifest = {'version': source, 'files': {name: retrieve.digest(name.encode()) for name in retrieve.SOURCE_FILES}}
    manifest_hash = retrieve.digest(encode(manifest))
    binding = {'source_version': source, 'source_manifest_sha256': manifest_hash,
               'auditor_sha256': manifest['files']['audit_context_extension_v1.py']}
    docs[f'{source}/deployment-manifest.json'] = manifest
    docs[f'{source}-deployment.json'] = {'phase': 'deploy', 'finished': 1.0, 'source': manifest,
                                        'manifest_sha256': manifest_hash, 'lock_inode': 26062851}
    reserved = {'phase': 'launch', 'started': 2.0, 'source': manifest, 'source_manifest_sha256': manifest_hash,
                'gpu_admission': {}, 'lock_inode': 26062851, 'attempt': 1}
    docs[f'{root}-launch-RESERVED.json'] = reserved
    docs[f'{root}-launch.json'] = {**reserved, 'status': 'launched', 'pid': 101, 'finished': 2.2}
    inputs = {'expanded-facts-v1/prepare/schedule.json': 'c' * 64}
    docs[f'{root}/prepare/RESERVED.json'] = {'status': 'reserved', 'started_at': 3.1,
        'source_manifest_sha256': manifest_hash, 'input_sha256': inputs}
    generation = {'schema_version': 'scale72-context-extension-preparation/v1', 'status': 'complete',
        'validation_passed': True, 'cpu_only': True, 'cuda_initialized': False,
        'source_manifest_sha256': manifest_hash, 'preparer_sha256': manifest['files']['prepare_context_extension_v1.py'],
        'input_sha256': inputs, 'finished_at': 3.8,
        'files': {'smoke-cases.json': '1' * 64, 'measured-cases.json': '2' * 64},
        'case_projection': [{'case_id': 'fresh-case', 'original_identity_sha256': 'a' * 64,
                             'source_token_hash': 'b' * 64}]}
    docs[f'{root}/prepare/generation-audit.json'] = generation
    docs[f'{root}/prepare/DONE.json'] = {key: value for key, value in generation.items() if key != 'case_projection'}
    for stage, count in (('smoke', 3), ('measured', 192)):
        docs[f'{root}/{stage}/rows.jsonl'] = [{'case': f'fresh-{index // 15}', 'generated_ids': [1],
                                             'answer': 'blue', 'gold': 'red'} for index in range(count * 15)]
        docs[f'{root}/{stage}/summary.json'] = {'case_count': count, 'repeats': 3}
        gates = {'row_count_exact': True, 'row_product_unique': True, 'all_logits_finite': True,
                 'dense_sparse_generated_token_eos_exact': True, 'native_split_native_output_exact': True,
                 'all_timing_logits_finite': True, 'all_terminal_tokens_captured': True,
                 'token_budget_geometry_present': True}
        docs[f'{root}/{stage}/protocol-gates.json'] = gates
        docs[f'{root}/{stage}/provenance.json'] = {'selected_step': 512,
            'selected_checkpoint_sha256': retrieve.CHECKPOINT_SHA256}
        docs[f'{root}/{stage}/warmup-8k.json'] = {'excluded_from_measurement': True}
        docs[f'{root}/{stage}/DONE.json'] = {'schema_version': 'scale72-context-extension-stage/v1',
            'status': 'complete', 'stage': f'context_extension_{stage}', 'protocol_passed': True,
            'checkpoint_sha256': retrieve.CHECKPOINT_SHA256, 'cases': count, 'raw_rows': count * 15}
    docs[f'{root}/audit/RESERVED.json'] = {'schema_version': 'scale72-context-extension-cpu-audit/v1',
        'status': 'reserved', 'started_at': 9.1, 'cpu_only': True, 'source': binding, 'input_sha256': inputs}
    docs[f'{root}/audit/CPU-proof.json'] = {'schema_version': 'scale72-context-extension-cpu-audit/v1',
        'status': 'complete', 'validation_passed': True, 'cpu_only': True, 'cuda_initialized': False,
        'source': binding, 'input_sha256': inputs, 'checkpoint_sha256': retrieve.CHECKPOINT_SHA256,
        'rows_checked': 2925, 'private_cases_exported': False, 'private_token_arrays_exported': False,
        'finished_at': 9.8}
    docs[f'{root}/audit/DONE.json'] = {'schema_version': 'scale72-context-extension-cpu-audit/v1',
        'status': 'complete', 'validation_passed': True, 'cpu_only': True, 'cuda_initialized': False,
        'source': binding, 'finished_at': 9.8}
    for index, stage in enumerate(retrieve.STAGES):
        docs[f'{root}/{stage}-exit.json'] = {'stage': stage, 'worker_pid': 200 + index, 'exit_code': 0,
            'started': 3.0 + 2 * index, 'finished': 4.0 + 2 * index,
            'gpu_admission': {} if stage in ('smoke', 'measured') else None}
    docs[f'{root}/supervisor.json'] = {'campaign': root, 'status': 'complete', 'pid': 101,
        'source': manifest, 'source_manifest_sha256': manifest_hash, 'lock_inode': 26062851,
        'started': 2.5, 'finished': 10.5}
    docs[f'{root}/DONE.json'] = {'status': 'complete', 'source_manifest_sha256': manifest_hash, 'finished': 10.5}
    relink(docs)
    return docs, manifest_hash


def blobs(docs: dict[str, Any]) -> dict[str, bytes]:
    return {name: b''.join(json.dumps(row, sort_keys=True).encode() + b'\n' for row in value)
            if name.endswith('.jsonl') else encode(value) for name, value in docs.items()}


def relink(docs: dict[str, Any]) -> None:
    root = retrieve.OUTPUT

    def hashed(relative: str) -> str:
        return retrieve.digest(blobs(docs)[f'{root}/{relative}'])

    prepared, generation = docs[f'{root}/prepare/DONE.json'], docs[f'{root}/prepare/generation-audit.json']
    generation['reservation_sha256'] = hashed('prepare/RESERVED.json')
    prepared.update({key: value for key, value in generation.items() if key not in {'case_projection', 'files'}})
    prepared['files'] = {**generation['files'], 'generation-audit.json': hashed('prepare/generation-audit.json')}
    prepared.update(smoke_cases_sha256=prepared['files']['smoke-cases.json'],
                    measured_cases_sha256=prepared['files']['measured-cases.json'],
                    generation_audit_sha256=prepared['files']['generation-audit.json'])
    stage_hashes = {}
    for stage in ('smoke', 'measured'):
        provenance = docs[f'{root}/{stage}/provenance.json']
        provenance['preparation'] = {'prepare_done_sha256': hashed('prepare/DONE.json'),
            'generation_audit_sha256': hashed('prepare/generation-audit.json'),
            'prepared_case_sha256': prepared['files'][f'{stage}-cases.json'],
            'preparation_source_manifest_sha256': prepared['source_manifest_sha256']}
        artifact_hashes = {key: hashed(f'{stage}/{filename}') for key, filename in {
            'rows': 'rows.jsonl', 'summary': 'summary.json', 'protocol_gates': 'protocol-gates.json',
            'provenance': 'provenance.json', 'warmup': 'warmup-8k.json'}.items()}
        stage_done = docs[f'{root}/{stage}/DONE.json']
        gates = docs[f'{root}/{stage}/protocol-gates.json']
        stage_done['protocol_gates'] = gates
        stage_done['required_protocol_gates'] = {key: value for key, value in gates.items()
            if stage == 'smoke' or key not in {'dense_sparse_generated_token_eos_exact', 'native_split_native_output_exact'}}
        stage_done['artifact_sha256'] = artifact_hashes
        docs[f'{root}/{stage}-exit.json']['done_sha256'] = hashed(f'{stage}/DONE.json')
        stage_hashes[stage] = {'DONE': hashed(f'{stage}/DONE.json'), 'exit': hashed(f'{stage}-exit.json'), **artifact_hashes}
    audit_reserved, proof, audit_done = (docs[f'{root}/audit/{filename}.json'] for filename in ('RESERVED', 'CPU-proof', 'DONE'))
    audit_reserved.update(stage_sha256=stage_hashes, prepare_done_sha256=hashed('prepare/DONE.json'))
    proof.update(stage_sha256=stage_hashes, prepare_done_sha256=hashed('prepare/DONE.json'),
        generation_audit_sha256=hashed('prepare/generation-audit.json'), prepared_files_sha256=prepared['files'],
        reservation_sha256=hashed('audit/RESERVED.json'))
    audit_done.update(proof_sha256=hashed('audit/CPU-proof.json'), reservation_sha256=hashed('audit/RESERVED.json'))
    for stage in retrieve.STAGES:
        docs[f'{root}/{stage}-exit.json']['done_sha256'] = hashed(f'{stage}/DONE.json')
    docs[f'{root}/supervisor.json']['stages'] = [docs[f'{root}/{stage}-exit.json'] for stage in retrieve.STAGES]
    docs[f'{root}/DONE.json'].update(supervisor_sha256=hashed('supervisor.json'),
        phase_done_sha256={stage: hashed(f'{stage}/DONE.json') for stage in retrieve.STAGES})


def bundle(docs: dict[str, Any]) -> dict[str, Any]:
    return {'campaign': retrieve.OUTPUT, 'status': 'complete', 'failure_markers_absent': True,
            'terminal_graph_verified': True, 'files': {name: {'sha256': retrieve.digest(raw),
                'bytes': len(raw), 'base64': base64.b64encode(raw).decode()} for name, raw in blobs(docs).items()}}


def test_complete_graph_and_private_case_hashes_need_no_private_files() -> None:
    docs, pin = artifacts()
    records = retrieve.validate_artifacts(blobs(docs), pin)
    assert len(records) == len(retrieve.ALLOWLIST) == 28
    assert not any(name.endswith('cases.json') or name.endswith('.log') for name in records)
    assert 'expanded-facts-v1/prepare/schedule.json' in docs[f'{retrieve.OUTPUT}/audit/CPU-proof.json']['input_sha256']


@pytest.mark.parametrize('mutation', ['supervisor_failed', 'exit_nonzero', 'exit_bool', 'cpu_failed', 'cpu_cuda',
    'cpu_reservation', 'stage_hash', 'source_origin', 'chronology', 'private_case_digest', 'row_count', 'smoke_gate',
    'integer_gate', 'checkpoint', 'launch_pid', 'prepare_failed', 'missing_proof'])
def test_terminal_or_hash_failure_refuses_before_install(mutation: str, tmp_path: Path) -> None:
    docs, pin = artifacts()
    root = retrieve.OUTPUT
    if mutation == 'supervisor_failed':
        docs[f'{root}/supervisor.json']['status'] = 'failed'
    elif mutation in {'exit_nonzero', 'exit_bool'}:
        docs[f'{root}/audit-exit.json']['exit_code'] = 9 if mutation == 'exit_nonzero' else False
    elif mutation == 'cpu_failed':
        docs[f'{root}/audit/CPU-proof.json']['validation_passed'] = False
    elif mutation == 'cpu_cuda':
        docs[f'{root}/audit/CPU-proof.json']['cuda_initialized'] = True
    elif mutation == 'source_origin':
        docs[f'{root}/audit/CPU-proof.json']['source']['auditor_sha256'] = 'f' * 64
    elif mutation == 'chronology':
        docs[f'{root}/measured-exit.json']['started'] = 1.5
    elif mutation == 'row_count':
        docs[f'{root}/smoke/rows.jsonl'].pop()
    elif mutation in {'smoke_gate', 'integer_gate'}:
        docs[f'{root}/smoke/protocol-gates.json']['row_count_exact'] = False if mutation == 'smoke_gate' else 1
    elif mutation == 'checkpoint':
        docs[f'{root}/measured/DONE.json']['checkpoint_sha256'] = 'f' * 64
    elif mutation == 'launch_pid':
        docs[f'{root}-launch.json']['pid'] = 999
    elif mutation == 'prepare_failed':
        docs[f'{root}/prepare/generation-audit.json']['validation_passed'] = False
    relink(docs)
    if mutation == 'cpu_reservation':
        docs[f'{root}/audit/CPU-proof.json']['reservation_sha256'] = 'f' * 64
    elif mutation == 'stage_hash':
        docs[f'{root}/DONE.json']['phase_done_sha256']['measured'] = 'f' * 64
    elif mutation == 'private_case_digest':
        docs[f'{root}/audit/CPU-proof.json']['prepared_files_sha256'] = {'smoke-cases.json': 'f' * 64}
    elif mutation == 'missing_proof':
        del docs[f'{root}/audit/CPU-proof.json']
    evidence = tmp_path / 'evidence'
    with pytest.raises(ValueError):
        retrieve.install_bundle(bundle(docs), evidence, pin)
    assert not evidence.exists()


def test_measured_low_quality_or_equivalence_failure_remains_transferable() -> None:
    docs, pin = artifacts()
    gates = docs[f'{retrieve.OUTPUT}/measured/protocol-gates.json']
    gates['dense_sparse_generated_token_eos_exact'] = False
    gates['native_split_native_output_exact'] = False
    docs[f'{retrieve.OUTPUT}/measured/summary.json']['quality_passed'] = False
    relink(docs)
    assert len(retrieve.validate_artifacts(blobs(docs), pin)) == 28


def test_failed_fixture_from_review_no_longer_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs, pin = artifacts()
    root = retrieve.OUTPUT
    docs[f'{root}/supervisor.json']['status'] = 'failed'
    docs[f'{root}/audit-exit.json']['exit_code'] = 9
    docs[f'{root}/audit/CPU-proof.json']['validation_passed'] = False
    relink(docs)
    install_remote_fixture(tmp_path, docs, monkeypatch)
    with pytest.raises(ValueError, match='supervisor'):
        retrieve.remote_retrieve(pin)
    (tmp_path / root / 'FAILED.json').write_text('{}')
    with pytest.raises(ValueError, match='failed attempt'):
        retrieve.remote_retrieve(pin)


def install_remote_fixture(root: Path, docs: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieve, 'ROOT', root)
    original = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: b'fixture-machine\n' if path == Path('/etc/machine-id') else original(path))
    monkeypatch.setattr(retrieve, 'MACHINE_SHA256', retrieve.digest(b'fixture-machine\n'))
    for name, raw in blobs(docs).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def test_remote_complete_to_local_install_and_identical_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs, pin = artifacts()
    remote = tmp_path / 'remote'
    install_remote_fixture(remote, docs, monkeypatch)
    result = retrieve.remote_retrieve(pin)
    evidence = tmp_path / 'evidence'
    first = retrieve.install_bundle(result, evidence, pin)
    before = {name: ((evidence / name).read_bytes(), (evidence / name).stat().st_mtime_ns) for name in retrieve.ALLOWLIST}
    second = retrieve.install_bundle(result, evidence, pin)
    assert first != second and first.is_file() and second.is_file()
    assert before == {name: ((evidence / name).read_bytes(), (evidence / name).stat().st_mtime_ns) for name in retrieve.ALLOWLIST}
    assert not any((remote / retrieve.OUTPUT / 'prepare' / name).exists() for name in ('smoke-cases.json', 'measured-cases.json'))


def test_conflicting_last_artifact_or_symlink_refuses_before_any_write(tmp_path: Path) -> None:
    docs, pin = artifacts()
    evidence = tmp_path / 'evidence'
    conflict = evidence / retrieve.ALLOWLIST[-1]
    conflict.parent.mkdir(parents=True)
    conflict.write_text('preserved')
    with pytest.raises(FileExistsError):
        retrieve.install_bundle(bundle(docs), evidence, pin)
    assert list(evidence.rglob('*.*')) == [conflict]
    assert conflict.read_text() == 'preserved'
    alternate = tmp_path / 'alias'
    alternate.symlink_to(evidence, target_is_directory=True)
    with pytest.raises(ValueError, match='symlinked'):
        retrieve.install_bundle(bundle(docs), alternate, pin)


@pytest.mark.parametrize('payload', [{'nested': [{'input_ids': [1]}]}, {'prefix': 'private'},
                                    {'answer': '<|im_start|>user'}, {'state_dict': {}}])
def test_private_payload_refused_remote_and_local(payload: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs, pin = artifacts()
    docs[f'{retrieve.OUTPUT}/smoke/warmup-8k.json'] = payload
    relink(docs)
    install_remote_fixture(tmp_path / 'remote', docs, monkeypatch)
    with pytest.raises(ValueError, match='private'):
        retrieve.remote_retrieve(pin)
    with pytest.raises(ValueError, match='private'):
        retrieve.install_bundle(bundle(docs), tmp_path / 'evidence', pin)
    assert not (tmp_path / 'evidence').exists()


def test_rendered_remote_executes_complete_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    docs, pin = artifacts()
    install_remote_fixture(tmp_path / 'remote', docs, monkeypatch)
    script = retrieve.render_remote(pin)
    assert 'ssh_transport' not in script and 'install_bundle' not in script
    exec(compile(script, '<rendered-context-retriever>', 'exec'), {})
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'complete' and len(result['files']) == 28


def test_local_ignores_forged_graph_verified_claim_and_checks_bytes(tmp_path: Path) -> None:
    docs, pin = artifacts()
    forged = bundle(docs)
    last = retrieve.ALLOWLIST[-1]
    raw = b'{"status":"failed"}\n'
    forged['files'][last] = {'sha256': retrieve.digest(raw), 'bytes': len(raw), 'base64': base64.b64encode(raw).decode()}
    with pytest.raises(ValueError):
        retrieve.install_bundle(forged, tmp_path / 'evidence', pin)
    damaged = copy.deepcopy(bundle(docs))
    damaged['files'][last]['bytes'] += 1
    with pytest.raises(ValueError, match='received evidence bytes'):
        retrieve.install_bundle(damaged, tmp_path / 'evidence', pin)
    assert not (tmp_path / 'evidence').exists()
