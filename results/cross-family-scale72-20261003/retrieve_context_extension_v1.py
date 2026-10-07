"""Retrieve only a complete, hash-linked context-extension evidence graph."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SOURCE = 'context-extension-src-v1'
OUTPUT = 'context-extension-v1'
STAGES = ('prepare', 'smoke', 'measured', 'audit')
SOURCE_FILES = {'prepare_context_extension_v1.py', 'evaluate_context_extension_v1.py',
                'supervise_context_extension_v1.py', 'audit_context_extension_v1.py'}
CHECKPOINT_SHA256 = '6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2'
MACHINE_SHA256 = '02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251'
MAX_BYTES = 64 * 1024 * 1024
ALLOWLIST = (
    f'{SOURCE}/deployment-manifest.json', f'{SOURCE}-deployment.json',
    f'{OUTPUT}-launch-RESERVED.json', f'{OUTPUT}-launch.json',
    f'{OUTPUT}/supervisor.json', f'{OUTPUT}/DONE.json',
    *(f'{OUTPUT}/{stage}-exit.json' for stage in STAGES),
    *(f'{OUTPUT}/prepare/{name}.json' for name in ('RESERVED', 'generation-audit', 'DONE')),
    *(f'{OUTPUT}/{stage}/{name}' for stage in ('smoke', 'measured') for name in
      ('rows.jsonl', 'summary.json', 'protocol-gates.json', 'provenance.json', 'warmup-8k.json', 'DONE.json')),
    *(f'{OUTPUT}/audit/{name}.json' for name in ('RESERVED', 'CPU-proof', 'DONE')),
)
FAILURE_PATHS = (f'{SOURCE}-deployment-FAILED.json', f'{OUTPUT}-launch-FAILED.json',
                 f'{OUTPUT}/FAILED.json', *(f'{OUTPUT}/{stage}/FAILED.json' for stage in STAGES))
FORBIDDEN = {'prefix', 'wrong_prefix', 'suffix', 'empty', 'input_ids', 'attention_mask',
             'state_dict', 'facts', 'schedule', 'tensor', 'tensors', 'token_ids',
             'source_input_ids', 'target_input_ids', 'source_token_ids', 'target_token_ids'}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def is_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def exact(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def timestamp(value: Any) -> float:
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, 'invalid receipt timestamp')
    return float(value)


def safe_projection(value: Any) -> None:
    if isinstance(value, dict):
        if set(value) & FORBIDDEN:
            raise ValueError('private input or tensor field in transferable evidence')
        for item in value.values():
            safe_projection(item)
    elif isinstance(value, list):
        for item in value:
            safe_projection(item)
    elif isinstance(value, str) and any(marker in value for marker in
             ('<|im_start|>', '<|start_header_id|>')):
        raise ValueError('private input text in transferable evidence')


def validate_artifacts(blobs: dict[str, bytes], manifest_sha256: str) -> dict[str, dict[str, Any]]:
    """Check the same complete metadata graph before remote export and local writes."""
    require(is_hash(manifest_sha256), 'reviewed source manifest pin unresolved')
    require(set(blobs) == set(ALLOWLIST), 'evidence inventory differs')
    records, documents = {}, {}
    for name, raw in blobs.items():
        require(isinstance(raw, bytes) and len(raw) <= MAX_BYTES, 'oversized or invalid evidence bytes')
        value = [json.loads(line) for line in raw.splitlines() if line] if name.endswith('.jsonl') else json.loads(raw)
        safe_projection(value)
        require(isinstance(value, list if name.endswith('.jsonl') else dict), 'evidence JSON shape differs')
        records[name] = {'sha256': digest(raw), 'bytes': len(raw)}
        documents[name] = value

    def read(relative: str) -> Any:
        return documents[f'{OUTPUT}/{relative}']

    def hashed(relative: str) -> str:
        return records[f'{OUTPUT}/{relative}']['sha256']

    manifest = documents[f'{SOURCE}/deployment-manifest.json']
    require(records[f'{SOURCE}/deployment-manifest.json']['sha256'] == manifest_sha256
            and manifest.get('version') == SOURCE and set(manifest.get('files', {})) == SOURCE_FILES
            and all(is_hash(value) for value in manifest['files'].values()), 'deployed source manifest differs')
    source_binding = {'source_version': SOURCE, 'source_manifest_sha256': manifest_sha256,
                      'auditor_sha256': manifest['files']['audit_context_extension_v1.py']}
    deployment = documents[f'{SOURCE}-deployment.json']
    launch_reserved = documents[f'{OUTPUT}-launch-RESERVED.json']
    launch = documents[f'{OUTPUT}-launch.json']
    require(deployment.get('phase') == 'deploy' and exact(deployment.get('source'), manifest)
            and deployment.get('manifest_sha256') == manifest_sha256
            and deployment.get('lock_inode') == 26062851, 'deployment binding differs')
    require(launch.get('status') == 'launched' and launch.get('phase') == 'launch'
            and type(launch.get('pid')) is int and launch['pid'] > 0
            and launch.get('attempt') == 1 and launch.get('lock_inode') == 26062851
            and launch.get('source_manifest_sha256') == manifest_sha256
            and exact(launch.get('source'), manifest)
            and exact({key: launch.get(key) for key in launch_reserved}, launch_reserved)
            and set(launch) == set(launch_reserved) | {'status', 'pid', 'finished'}, 'launch reservation differs')
    require(timestamp(deployment.get('finished')) <= timestamp(launch.get('started'))
            <= timestamp(launch.get('finished')), 'deployment/launch chronology differs')
    supervisor, done = read('supervisor.json'), read('DONE.json')
    require(supervisor.get('campaign') == OUTPUT and supervisor.get('status') == 'complete'
            and type(supervisor.get('pid')) is int and supervisor['pid'] == launch['pid']
            and supervisor.get('source_manifest_sha256') == manifest_sha256
            and exact(supervisor.get('source'), manifest) and supervisor.get('lock_inode') == 26062851,
            'successful terminal supervisor required')
    require(done.get('status') == 'complete' and done.get('supervisor_sha256') == hashed('supervisor.json')
            and done.get('source_manifest_sha256') == manifest_sha256
            and exact(done.get('phase_done_sha256'), {stage: hashed(f'{stage}/DONE.json') for stage in STAGES})
            and exact(done.get('finished'), supervisor.get('finished')), 'campaign terminal hash graph differs')
    exits = [read(f'{stage}-exit.json') for stage in STAGES]
    require(exact(supervisor.get('stages'), exits), 'supervisor/exit receipts differ')
    previous = timestamp(supervisor.get('started'))
    require(previous >= timestamp(launch.get('started')), 'supervisor started before admission')
    for stage, receipt in zip(STAGES, exits, strict=True):
        require(receipt.get('stage') == stage and type(receipt.get('exit_code')) is int
                and receipt['exit_code'] == 0 and type(receipt.get('worker_pid')) is int
                and receipt['worker_pid'] > 0 and receipt.get('done_sha256') == hashed(f'{stage}/DONE.json'),
                'successful stage exit and matching DONE required')
        require(previous <= timestamp(receipt.get('started')) <= timestamp(receipt.get('finished')),
                'stage receipt chronology differs')
        require((receipt.get('gpu_admission') is None) if stage in ('prepare', 'audit')
                else isinstance(receipt.get('gpu_admission'), dict), 'stage GPU/CPU admission differs')
        previous = timestamp(receipt['finished'])
    require(previous <= timestamp(supervisor.get('finished')), 'supervisor completed before stages')

    prepared, generation, reservation = read('prepare/DONE.json'), read('prepare/generation-audit.json'), read('prepare/RESERVED.json')
    private_names = {'smoke-cases.json', 'measured-cases.json'}
    declared = prepared.get('files', {})
    require(isinstance(declared, dict) and set(declared) == private_names | {'generation-audit.json'}
            and all(is_hash(value) for value in declared.values())
            and declared['generation-audit.json'] == hashed('prepare/generation-audit.json'), 'prepared artifact declarations differ')
    require(exact(generation.get('files'), {name: declared[name] for name in private_names})
            and prepared.get('smoke_cases_sha256') == declared['smoke-cases.json']
            and prepared.get('measured_cases_sha256') == declared['measured-cases.json']
            and prepared.get('generation_audit_sha256') == declared['generation-audit.json'],
            'private case hash declarations differ')
    for value in (prepared, generation):
        require(value.get('schema_version') == 'scale72-context-extension-preparation/v1'
                and value.get('status') == 'complete' and value.get('validation_passed') is True
                and value.get('cpu_only') is True and value.get('cuda_initialized') is False
                and value.get('source_manifest_sha256') == manifest_sha256
                and value.get('preparer_sha256') == manifest['files']['prepare_context_extension_v1.py']
                and value.get('reservation_sha256') == hashed('prepare/RESERVED.json')
                and exact(value.get('input_sha256'), reservation.get('input_sha256')),
                'preparation proof/source/reservation differs')
    require(reservation.get('status') == 'reserved' and reservation.get('source_manifest_sha256') == manifest_sha256
            and timestamp(exits[0]['started']) <= timestamp(reservation.get('started_at'))
            <= timestamp(prepared.get('finished_at')) <= timestamp(exits[0]['finished']),
            'preparation reservation chronology differs')

    stage_hashes = {}
    for stage, count in (('smoke', 3), ('measured', 192)):
        stage_done, provenance, gates = read(f'{stage}/DONE.json'), read(f'{stage}/provenance.json'), read(f'{stage}/protocol-gates.json')
        artifacts = {key: hashed(f'{stage}/{filename}') for key, filename in {
            'rows': 'rows.jsonl', 'summary': 'summary.json', 'protocol_gates': 'protocol-gates.json',
            'provenance': 'provenance.json', 'warmup': 'warmup-8k.json'}.items()}
        require(stage_done.get('schema_version') == 'scale72-context-extension-stage/v1'
                and stage_done.get('status') == 'complete' and stage_done.get('stage') == f'context_extension_{stage}'
                and stage_done.get('protocol_passed') is True and stage_done.get('checkpoint_sha256') == CHECKPOINT_SHA256
                and type(stage_done.get('cases')) is int and stage_done['cases'] == count
                and type(stage_done.get('raw_rows')) is int and stage_done['raw_rows'] == count * 15
                and len(read(f'{stage}/rows.jsonl')) == count * 15
                and exact(stage_done.get('artifact_sha256'), artifacts), 'GPU output hash/count/protocol differs')
        require(bool(gates) and all(type(value) is bool for value in gates.values())
                and exact(stage_done.get('protocol_gates'), gates), 'GPU protocol gate claims differ')
        required = {key: value for key, value in gates.items() if stage == 'smoke' or key not in {
            'dense_sparse_generated_token_eos_exact', 'native_split_native_output_exact'}}
        require(bool(required) and all(required.values()) and exact(stage_done.get('required_protocol_gates'), required),
                'required GPU protocol gate failed')
        require(exact(provenance.get('preparation'), {
            'prepare_done_sha256': hashed('prepare/DONE.json'),
            'generation_audit_sha256': hashed('prepare/generation-audit.json'),
            'prepared_case_sha256': declared[f'{stage}-cases.json'],
            'preparation_source_manifest_sha256': manifest_sha256})
            and provenance.get('selected_step') == 512
            and provenance.get('selected_checkpoint_sha256') == CHECKPOINT_SHA256,
            'GPU provenance/preparation binding differs')
        stage_hashes[stage] = {'DONE': hashed(f'{stage}/DONE.json'), 'exit': hashed(f'{stage}-exit.json'), **artifacts}

    proof, audit_done, audit_reserved = read('audit/CPU-proof.json'), read('audit/DONE.json'), read('audit/RESERVED.json')
    for value in (proof, audit_done):
        require(value.get('schema_version') == 'scale72-context-extension-cpu-audit/v1'
                and value.get('status') == 'complete' and value.get('validation_passed') is True
                and value.get('cpu_only') is True and value.get('cuda_initialized') is False
                and value.get('reservation_sha256') == hashed('audit/RESERVED.json')
                and exact(value.get('source'), source_binding), 'successful CPU proof/source/reservation required')
    require(audit_done.get('proof_sha256') == hashed('audit/CPU-proof.json')
            and audit_reserved.get('status') == 'reserved' and audit_reserved.get('cpu_only') is True
            and exact(audit_reserved.get('source'), source_binding)
            and exact(proof.get('stage_sha256'), stage_hashes)
            and exact(audit_reserved.get('stage_sha256'), stage_hashes)
            and proof.get('prepare_done_sha256') == hashed('prepare/DONE.json')
            and audit_reserved.get('prepare_done_sha256') == hashed('prepare/DONE.json')
            and proof.get('generation_audit_sha256') == hashed('prepare/generation-audit.json')
            and exact(proof.get('prepared_files_sha256'), declared)
            and exact(proof.get('input_sha256'), prepared.get('input_sha256'))
            and exact(audit_reserved.get('input_sha256'), proof.get('input_sha256'))
            and proof.get('checkpoint_sha256') == CHECKPOINT_SHA256
            and type(proof.get('rows_checked')) is int and proof['rows_checked'] == 2925
            and proof.get('private_cases_exported') is False and proof.get('private_token_arrays_exported') is False,
            'CPU proof terminal/artifact graph differs')
    require(timestamp(exits[3]['started']) <= timestamp(audit_reserved.get('started_at'))
            <= timestamp(proof.get('finished_at')) <= timestamp(exits[3]['finished'])
            and exact(audit_done.get('finished_at'), proof.get('finished_at')), 'CPU proof chronology differs')
    return records


def remote_retrieve(manifest_sha256: str) -> dict[str, Any]:
    root = ROOT
    if digest(Path('/etc/machine-id').read_bytes()) != MACHINE_SHA256:
        raise RuntimeError('wrong machine')
    require(is_hash(manifest_sha256), 'reviewed source manifest pin unresolved')
    require(not any((root / name).exists() for name in FAILURE_PATHS), 'failed attempt cannot be exported as complete')
    done = root / OUTPUT / 'DONE.json'
    if not done.is_file() or json.loads(done.read_bytes()).get('status') != 'complete':
        return {'campaign': OUTPUT, 'status': 'not_complete', 'time': time.time()}
    blobs = {}
    for name in ALLOWLIST:
        path = root / name
        if path.resolve() != path or not path.is_file() or path.stat().st_size > MAX_BYTES:
            raise ValueError('missing, unsafe or oversized allowlisted evidence')
        blobs[name] = path.read_bytes()
    records = validate_artifacts(blobs, manifest_sha256)
    require(not any((root / name).exists() for name in FAILURE_PATHS)
            and all(digest((root / name).read_bytes()) == record['sha256'] for name, record in records.items()),
            'completed evidence changed during collection')
    return {'campaign': OUTPUT, 'status': 'complete', 'time': time.time(),
            'failure_markers_absent': True, 'terminal_graph_verified': True,
            'files': {name: {**records[name], 'base64': base64.b64encode(raw).decode()} for name, raw in blobs.items()}}


def render_remote(manifest_sha256: str) -> str:
    require(is_hash(manifest_sha256), 'reviewed source manifest pin unresolved')
    constants = {name: globals()[name] for name in ('SOURCE', 'OUTPUT', 'STAGES', 'SOURCE_FILES', 'CHECKPOINT_SHA256',
                 'MACHINE_SHA256', 'MAX_BYTES', 'ALLOWLIST', 'FAILURE_PATHS', 'FORBIDDEN')}
    helpers = (require, digest, is_hash, exact, timestamp, safe_projection, validate_artifacts, remote_retrieve)
    return ('import base64,hashlib,json,math,time\nfrom pathlib import Path\nfrom typing import Any\n'
            + f'ROOT=Path({str(ROOT)!r})\n' + ''.join(f'{name}={value!r}\n' for name, value in constants.items())
            + '\n'.join(inspect.getsource(helper) for helper in helpers)
            + f'\nprint(json.dumps(remote_retrieve({manifest_sha256!r}),allow_nan=False))\n')


def install_bundle(value: dict[str, Any], evidence: Path, manifest_sha256: str) -> Path:
    require(value.get('status') == 'complete' and value.get('campaign') == OUTPUT
            and value.get('failure_markers_absent') is True and value.get('terminal_graph_verified') is True
            and set(value.get('files', {})) == set(ALLOWLIST), 'returned completed evidence inventory differs')
    blobs = {}
    for name, record in value['files'].items():
        raw = base64.b64decode(record['base64'], validate=True)
        require(type(record.get('bytes')) is int and record['bytes'] == len(raw) <= MAX_BYTES
                and digest(raw) == record.get('sha256'), 'received evidence bytes differ')
        blobs[name] = raw
    records = validate_artifacts(blobs, manifest_sha256)
    require(evidence.resolve() == evidence, 'symlinked evidence directory refused')
    destinations = {name: evidence / name for name in blobs}
    require(not any((evidence / name).exists() for name in FAILURE_PATHS), 'preserve local failed attempt evidence')
    for name, path in destinations.items():
        require(path.resolve() == path, 'symlinked local evidence path refused')
        if path.exists() and (not path.is_file() or path.read_bytes() != blobs[name]):
            raise FileExistsError('preserve different existing evidence')
    for name, path in destinations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(blobs[name])
            path.chmod(0o444)
    receipt = evidence / f'context-extension-v1-transfer-{time.time_ns()}.json'
    with receipt.open('x') as stream:
        json.dump({'campaign': OUTPUT, 'files': records, 'retrieved_at': time.time(),
                   'terminal_graph_verified': True, 'failure_markers_absent': True,
                   'private_cases_or_token_arrays_exported': False}, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    receipt.chmod(0o444)
    return receipt


def main() -> None:
    from deploy_expanded_facts_fresh_final_v1 import ssh_transport
    from operate_context_extension_v1 import MANIFEST_SHA256

    require(isinstance(MANIFEST_SHA256, str), 'reviewed source manifest pin unresolved')
    assert isinstance(MANIFEST_SHA256, str)
    value = ssh_transport(render_remote(MANIFEST_SHA256), 180)
    if value.get('status') != 'complete':
        print(json.dumps(value))
        return
    receipt = install_bundle(value, HERE / 'remote-evidence', MANIFEST_SHA256)
    print(json.dumps({'status': 'complete', 'files': len(ALLOWLIST), 'receipt': str(receipt)}))


if __name__ == '__main__':
    main()
