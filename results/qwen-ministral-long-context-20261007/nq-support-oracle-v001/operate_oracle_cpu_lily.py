"""Bounded CPU-only token preparation for fixed gold-assisted support-oracle DEV48.

No SSH, automatic queue, retry, cohort selection, training, or final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
HOST = 'ubuntu@68.209.73.165'
VERSION = 'nq-support-oracle-cpu-v001-deployment-v001'
PRIOR = ROOT + '/nq-native-operator-v002'
PRIOR_DEPLOYMENT_SHA = '0b9e6f84968ab63beca5925c66c2184a9dc8610a1915c549fe33add42352e5ec'
NATIVE_SHA = '536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
BINDING = ROOT + '/runs/nq-native-v001-lily-bind-v002-20261014T082439814280Z/cpu-bindings.json'
BINDING_SHA = '0ffb3d80a5f513d66526468a8274f2cf9bb9bd4382681ccda1f32715a4738939'
CORE = 'nq-support-oracle-v001/support_oracle.py'
PROMPT = 'nq-native-prompt-v002/prompt.txt'
FILES = {
    CORE: '985a5e8f4cab6030bb047c2d6d050ad97df64a5fffb1aad1c6e140c9cc485b12',
    'NQ-SUPPORT-ORACLE-NEXT-STEP.md': 'f7416fcc7985d1144649e71d884693fa7c5b51cc8aeee0b08b22bd38d63bcb68',
    'NQ-PROMPT-V002-DEVELOPMENT-PLAN.md': '80c568af6a0180111dc38f172fcaaa17352d5555cefe7dffa26f4a62a08fb27a',
    'nq-native-candidate-v001/contracts.py': '3767628700deb7339f263ba122dc2002772fa6312c1e883f0ec28292725d1f8b',
    'nq-native-candidate-v001/harness.py': 'b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65',
    PROMPT: 'e91bac9fd81af03f617555b814520e46221037dcd8613fdfd5b21d7da72c3cd9',
}
LIMITS = {'cpu-preflight': (600, 8 * 1024**3)}
SCOPE = dict(gold_assisted=True, benchmark_eligible=False, training_eligible=False,
    headroom_certification_eligible=False, final_eligible=False, transfer_success=False,
    original_budget_is_provenance_only=True, long_context_benchmark=False,
    selection_uses_model_outcomes=False, original_gates_changed=False, cases_dropped=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bound_json(path, expected):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and sha(path) == expected, 'bound file changed: ' + str(path))
    return json.loads(path.read_text())


def write_json(path, value, exclusive=False):
    path = Path(path)
    temp = path if exclusive else path.with_name(path.name + '.tmp')
    with temp.open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        temp.replace(path)


def load_module(path, expected, name):
    require(sha(path) == expected, 'module bytes changed')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native():
    n = load_module(Path(PRIOR) / 'operate_native_lily.py', NATIVE_SHA, 'prompt_prior_native')
    n.verify_deployment(PRIOR, PRIOR_DEPLOYMENT_SHA)
    return n


def package(campaign, output_archive):
    campaign = Path(campaign)
    payload = {name: (campaign / name).read_bytes() for name in FILES}
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in FILES.items()), 'frozen prompt/core/plan changed')
    payload['operate_oracle_cpu_lily.py'] = Path(__file__).read_bytes()
    manifest = dict(version=VERSION, host=HOST, directory=ROOT + '/' + VERSION,
                    files={n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
                    prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, native_operator_sha256=NATIVE_SHA, scope=SCOPE,
                    binding_path=BINDING, binding_sha256=BINDING_SHA, limits=LIMITS)
    payload['deployment.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    with Path(output_archive).open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w') as archive:
            for name, value in sorted(payload.items()):
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode, entry.mtime = len(value), 0o600, 0
                archive.addfile(entry, io.BytesIO(value))
    return dict(archive=str(output_archive), archive_sha256=sha(output_archive),
                deployment_sha256=hashlib.sha256(payload['deployment.json']).hexdigest(), manifest=manifest)


def identity(manifest, bundle):
    require(manifest.get('version') == VERSION and manifest.get('host') == HOST
            and manifest.get('directory') == str(bundle), 'deployment identity mismatch')
    require(set(manifest['files']) == set(FILES) | {'operate_oracle_cpu_lily.py'}
            and all(manifest['files'].get(n) == h for n, h in FILES.items()), 'payload identity mismatch')
    require(manifest.get('prior_deployment_sha256') == PRIOR_DEPLOYMENT_SHA
            and manifest.get('native_operator_sha256') == NATIVE_SHA
            and manifest.get('binding_path') == BINDING and manifest.get('binding_sha256') == BINDING_SHA
            and manifest.get('limits') == {k: list(v) for k, v in LIMITS.items()}
            and manifest.get('scope') == SCOPE, 'dependency/limits mismatch')


def install(archive, archive_sha, deployment_sha, destination):
    require(str(destination) == ROOT + '/' + VERSION, 'fresh fixed destination required')
    require(sha(archive) == archive_sha, 'archive hash mismatch')
    with tarfile.open(archive) as source:
        members = source.getmembers()
        names = set(FILES) | {'operate_oracle_cpu_lily.py', 'deployment.json'}
        require(len(members) == len(names) and {m.name for m in members} == names, 'archive allowlist mismatch')
        require(all(m.isfile() and m.size <= 8 * 1024**2 for m in members), 'invalid archive member')
        payload = {m.name: source.extractfile(m).read() for m in members}
    require(hashlib.sha256(payload['deployment.json']).hexdigest() == deployment_sha, 'deployment hash mismatch')
    manifest = json.loads(payload['deployment.json'])
    identity(manifest, destination)
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in manifest['files'].items()), 'payload changed')
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for name, data in payload.items():
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    return manifest


def verify_deployment(bundle, deployment_sha):
    bundle = Path(bundle)
    require(str(bundle) == ROOT + '/' + VERSION, 'unexpected deployment directory')
    manifest = bound_json(bundle / 'deployment.json', deployment_sha)
    identity(manifest, bundle)
    for name, digest in manifest['files'].items():
        require(not (bundle / name).is_symlink() and sha(bundle / name) == digest, 'deployed payload changed')
    return manifest


def check_binding(n):
    binding = bound_json(BINDING, BINDING_SHA)
    n.validate_binding_shape(binding, PRIOR_DEPLOYMENT_SHA)
    return binding


def load_runtime(bundle, binding, n):
    require(not any(name in sys.modules for name in ('contracts', 'harness')), 'fresh core imports required')
    core_dir = Path(bundle) / 'nq-native-candidate-v001'
    sys.path.insert(0, str(core_dir))
    contracts = load_module(core_dir / 'contracts.py', FILES['nq-native-candidate-v001/contracts.py'], 'contracts')
    sys.modules['contracts'] = contracts
    harness = load_module(core_dir / 'harness.py', FILES['nq-native-candidate-v001/harness.py'], 'oracle_harness')
    modules = harness.components(binding['production_dir'], Path(PRIOR) / 'scoring')
    from transformers import AutoConfig, AutoTokenizer, MistralCommonBackend
    source = AutoTokenizer.from_pretrained(n.SOURCE, local_files_only=True)
    target = MistralCommonBackend.from_pretrained(n.TARGET, local_files_only=True)
    identity = n.certify_tokenizer_identity(source, target, binding)
    require(AutoConfig.from_pretrained(n.SOURCE, local_files_only=True).max_position_embeddings == 40960,
            'source context changed')
    runtime = dict(encode=modules['tokenization'].encode_with_offsets,
        source_tokenizer=source, target_tokenizer=target,
        source_protocol=modules['chat_protocol'].ChatProtocol.build(source),
        target_protocol=modules['chat_protocol'].ChatProtocol.build(target), tokenizer_identity=identity)
    return runtime


def tokenize_case(case, runtime, prompt, core):
    require(case['split'] == 'dev' and case.get('gold_assisted') is True
            and all(case.get(k) is False for k in ('benchmark_eligible', 'training_eligible',
                'headroom_certification_eligible', 'final_eligible')), 'excerpt scope mismatch')
    require('budget' not in case and case['original_budget'] in (16384, 32768), 'excerpt budget is provenance only')
    require(case['question'].strip(), 'empty original question')
    query = prompt.replace('{question}', case['question'])
    streams = {}
    for name in ('source', 'target'):
        tokenizer, protocol = runtime[name + '_tokenizer'], runtime[name + '_protocol']
        doc, offsets = runtime['encode'](tokenizer, case['prefix'])
        question, _ = runtime['encode'](tokenizer, query)
        prefix, suffix = protocol.prefix(doc), protocol.suffix(question)
        streams[name] = dict(document_tokens=len(doc), query_tokens=len(question),
            chat_front_tokens=len(protocol.front), chat_back_tokens=len(protocol.back),
            prefix_tokens=len(prefix), suffix_tokens=len(suffix), framed_input_tokens=len(prefix)+len(suffix),
            reserve_tokens=256, total_with_reserve=len(prefix)+len(suffix)+256,
            document_ids_sha256=core.digest(doc), query_ids_sha256=core.digest(question),
            prefix_ids_sha256=core.digest(prefix), suffix_ids_sha256=core.digest(suffix),
            offsets_sha256=core.digest(offsets))
    return dict(id=case['id'], original_budget=case['original_budget'], excerpt_case_sha256=core.digest(case),
        query_sha256=core.sha(query), prompt_sha256=FILES[PROMPT], streams=streams,
        model_token_lengths_verified=True, **SCOPE)


def validate_token_lengths(tokens):
    require(tokens['streams']['source']['total_with_reserve'] <= 40960, 'source resource cap exceeded')
    require(tokens['streams']['target']['total_with_reserve'] <= tokens['original_budget'], 'target resource upper bound exceeded')


def derive(bundle, binding, runtime, output):
    core = load_module(Path(bundle) / CORE, FILES[CORE], 'support_oracle_cpu_core')
    original_bundle = Path(binding['manifest_path']).parent
    require(sha(binding['manifest_path']) == core.MANIFEST_SHA, 'original DEV manifest changed')
    originals = core.load_cases(original_bundle)
    projection, scoring = core.load_scorers(Path(PRIOR) / 'scoring')
    prompt = (Path(bundle) / PROMPT).read_text()
    require(sha(Path(bundle) / PROMPT) == FILES[PROMPT], 'frozen v002 prompt changed')
    output = Path(output)
    output.mkdir(exist_ok=False)
    for name in ('cases', 'fixtures', 'tokens'):
        (output / name).mkdir()
    receipt = dict(version=VERSION, status='running', split='dev', original_manifest_sha256=core.MANIFEST_SHA,
        transform_sha256=FILES[CORE], prompt_sha256=FILES[PROMPT], scorer_files=core.SCORER_HASHES,
        tokenizer_identity=runtime['tokenizer_identity'], original_case_ids=[c['id'] for _, c in originals],
        cases=[], failures=[], models_loaded=False, source_weights_loaded=False, cuda_initialized=False,
        final_accessed=False, model_token_lengths_verified=False, **SCOPE)
    for entry, original in originals:
        row = dict(id=original['id'], original_budget=original['budget'], status='checking',
            original_case_path=str(original_bundle / entry['path']), original_case_file_sha256=entry['sha256'])
        try:
            before = core.digest(original)
            case, derivation = core.transform_case(original)
            fixtures = core.verify_roundtrips(case, derivation, projection, scoring)
            require(core.digest(original) == before, 'original case mutated')
            # Save derivation and adapter fixtures even if later token resource checks fail.
            for folder, value in (('cases', case), ('fixtures', dict(id=case['id'], fixture_only=True,
                                                    derivation=derivation, fixtures=fixtures))):
                path = output / folder / (case['id'] + '.json')
                write_json(path, value, True)
                row[folder] = dict(path=str(path.relative_to(output)), sha256=sha(path))
            tokens = tokenize_case(case, runtime, prompt, core)
            path = output / 'tokens' / (case['id'] + '.json')
            write_json(path, tokens, True)
            row.update(token_receipt=dict(path=str(path.relative_to(output)), sha256=sha(path)),
                actual_lengths={name: {key: value for key, value in stream.items() if not key.endswith('_sha256')}
                                for name, stream in tokens['streams'].items()},
                positive_annotation_span_sets=len(fixtures),
                short_spans_roundtripped=sum(len(f['expected_original_token_spans']) for f in fixtures))
            validate_token_lengths(tokens)
            row['status'] = 'complete'
        except Exception:
            row.update(status='failed', error=traceback.format_exc())
            receipt['failures'].append(dict(id=row['id'], error=row['error']))
        receipt['cases'].append(row)
        write_json(output / 'preparation.json', receipt)
    require(core.load_cases(original_bundle) == originals, 'immutable original inputs changed')
    receipt.update(status='failed' if receipt['failures'] else 'complete',
                   model_token_lengths_verified=not receipt['failures'])
    write_json(output / 'preparation.json', receipt)
    validate_preparation(receipt)
    return receipt


def validate_preparation(row):
    expected = dict(version=VERSION, status='complete', split='dev', transform_sha256=FILES[CORE],
        prompt_sha256=FILES[PROMPT], models_loaded=False, source_weights_loaded=False,
        cuda_initialized=False, final_accessed=False, model_token_lengths_verified=True, **SCOPE)
    require(all(row.get(k) == v for k, v in expected.items()), 'CPU preparation scope/completion mismatch')
    require(row.get('failures') == [] and len(row.get('cases', [])) == 48
            and len(set(row.get('original_case_ids', []))) == 48
            and [c['id'] for c in row['cases']] == row['original_case_ids']
            and all(c['status'] == 'complete' for c in row['cases']), 'all48 cases must complete without filtering')
    return row


def run_worker(bundle, deployment_sha, directory):
    output = Path(directory) / 'result'
    output.mkdir(exist_ok=False)
    state = dict(status='checking', stage='cpu-preflight', deployment_sha256=deployment_sha,
        prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, binding_sha256=BINDING_SHA,
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False, started=time.time(), **SCOPE)
    write_json(output / 'worker-receipt.json', state, True)
    try:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU requires CUDA hidden')
        verify_deployment(bundle, deployment_sha)
        n = native()
        binding = check_binding(n)
        import torch
        require(not torch.cuda.is_initialized(), 'CUDA initialized before CPU preparation')
        torch.set_num_threads(8)
        n.verify_assets(binding, PRIOR)
        runtime = load_runtime(bundle, binding, n)
        require(not torch.cuda.is_initialized(), 'tokenizer loader initialized CUDA')
        derive(bundle, binding, runtime, output / 'preparation')
        require(not torch.cuda.is_initialized(), 'CPU preparation initialized CUDA')
        state.update(status='completed', finished=time.time(), preparation_sha256=sha(output / 'preparation/preparation.json'))
        write_json(output / 'worker-receipt.json', state)
        return state
    except BaseException:
        state.update(status='failed', error=traceback.format_exc(), finished=time.time())
        if 'torch' in sys.modules:
            state['cuda_initialized'] = sys.modules['torch'].cuda.is_initialized()
        write_json(output / 'worker-receipt.json', state)
        raise


def admit(bundle, deployment_sha, attempt):
    verify_deployment(bundle, deployment_sha)
    require(Path(attempt).name == attempt and attempt.startswith('nq-support-oracle-v001-lily-cpu-preflight-'), 'invalid CPU attempt')
    n = native()
    check_binding(n)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation='cpu-preflight', attempt=attempt,
        deployment_sha256=deployment_sha, binding_sha256=BINDING_SHA, **SCOPE)
    write_json(directory / 'launch-receipt.json', receipt, True)
    try:
        write_json(Path(ROOT) / (VERSION + '-cpu-preflight-intent.json'), receipt, True)
        command = [ROOT + '/runtime/bin/python', '-u', str(Path(bundle) / 'operate_oracle_cpu_lily.py'),
                   '_worker', '--deployment-sha256', deployment_sha, '--directory', str(directory)]
        supervisor = ['/usr/bin/python3', str(Path(bundle) / 'operate_oracle_cpu_lily.py'), '_supervise',
                      '--directory', str(directory), '--command', json.dumps(command)]
        receipt.update(stage='admitted', worker_command=command, limits=LIMITS['cpu-preflight'])
        write_json(directory / 'launch-receipt.json', receipt)
        with (directory / 'supervisor.log').open('x') as log:
            process = subprocess.Popen(supervisor, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True)
        receipt.update(stage='supervisor-started', supervisor_pid=process.pid)
        write_json(directory / 'launch-receipt.json', receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc())
        write_json(directory / 'launch-receipt.json', receipt)
        raise


def supervise(directory, command):
    n = native()
    g, _, _ = n.helpers(PRIOR)
    seconds, rss = LIMITS['cpu-preflight']
    return g.supervise(directory, [], command, 'cpu-preflight', seconds=seconds, rss_limit=rss)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    pack = sub.add_parser('package')
    pack.add_argument('--campaign', required=True)
    pack.add_argument('--output', required=True)
    deploy = sub.add_parser('install')
    for name in ('archive', 'archive-sha256', 'deployment-sha256'):
        deploy.add_argument('--' + name, required=True)
    launch = sub.add_parser('admit')
    for name in ('deployment-sha256', 'attempt'):
        launch.add_argument('--' + name, required=True)
    work = sub.add_parser('_worker')
    for name in ('deployment-sha256', 'directory'):
        work.add_argument('--' + name, required=True)
    supervisor = sub.add_parser('_supervise')
    for name in ('directory', 'command'):
        supervisor.add_argument('--' + name, required=True)
    args = parser.parse_args(argv)
    bundle = Path(__file__).resolve().parent
    if args.action == 'package':
        result = package(args.campaign, args.output)
    elif args.action == 'install':
        result = install(args.archive, args.archive_sha256, args.deployment_sha256, ROOT + '/' + VERSION)
    elif args.action == 'admit':
        result = admit(bundle, args.deployment_sha256, args.attempt)
    elif args.action == '_worker':
        result = run_worker(bundle, args.deployment_sha256, args.directory)
    else:
        result = supervise(args.directory, json.loads(args.command))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
