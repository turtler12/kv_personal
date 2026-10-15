"""Explicit bounded prompt-v002 CPU derivation / target-only DEV48 admission.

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
VERSION = 'nq-native-prompt-v002-deployment-v002'
PRIOR = ROOT + '/nq-native-operator-v002'
PRIOR_DEPLOYMENT_SHA = '0b9e6f84968ab63beca5925c66c2184a9dc8610a1915c549fe33add42352e5ec'
NATIVE_SHA = '536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
BINDING = ROOT + '/runs/nq-native-v001-lily-bind-v002-20261014T082439814280Z/cpu-bindings.json'
BINDING_SHA = '0ffb3d80a5f513d66526468a8274f2cf9bb9bd4382681ccda1f32715a4738939'
FILES = {
    'NQ-PROMPT-V002-DEVELOPMENT-PLAN.md': '80c568af6a0180111dc38f172fcaaa17352d5555cefe7dffa26f4a62a08fb27a',
    'nq-native-candidate-v001/contracts.py': '3767628700deb7339f263ba122dc2002772fa6312c1e883f0ec28292725d1f8b',
    'nq-native-candidate-v001/harness.py': 'b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65',
    'nq-native-prompt-v002/prompt_variant.py': 'e9436c223342b82e569830a7917f6bc15b39f13b392f848eed65d9817fca7063',
    'nq-native-prompt-v002/prompt.txt': 'e91bac9fd81af03f617555b814520e46221037dcd8613fdfd5b21d7da72c3cd9',
}
LIMITS = {'cpu-preflight': (600, 8 * 1024**3), 'gpu': (2700, 64 * 1024**3)}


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
    payload['operate_prompt_lily.py'] = Path(__file__).read_bytes()
    manifest = dict(version=VERSION, host=HOST, directory=ROOT + '/' + VERSION,
                    files={n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
                    prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, native_operator_sha256=NATIVE_SHA,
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
    require(set(manifest['files']) == set(FILES) | {'operate_prompt_lily.py'}
            and all(manifest['files'].get(n) == h for n, h in FILES.items()), 'payload identity mismatch')
    require(manifest.get('prior_deployment_sha256') == PRIOR_DEPLOYMENT_SHA
            and manifest.get('native_operator_sha256') == NATIVE_SHA
            and manifest.get('binding_path') == BINDING and manifest.get('binding_sha256') == BINDING_SHA
            and manifest.get('limits') == {k: list(v) for k, v in LIMITS.items()}, 'dependency/limits mismatch')


def install(archive, archive_sha, deployment_sha, destination):
    require(str(destination) == ROOT + '/' + VERSION, 'fresh fixed destination required')
    require(sha(archive) == archive_sha, 'archive hash mismatch')
    with tarfile.open(archive) as source:
        members = source.getmembers()
        names = set(FILES) | {'operate_prompt_lily.py', 'deployment.json'}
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


def validate_derivation(row):
    require(row.get('version') == 'nq-native-prompt-v002' and row.get('status') == 'complete'
            and row.get('split') == 'dev' and row.get('failures') == [], 'incomplete CPU derivation')
    require(row.get('plan_sha256') == FILES['NQ-PROMPT-V002-DEVELOPMENT-PLAN.md']
            and row.get('prompt_sha256') == FILES['nq-native-prompt-v002/prompt.txt'], 'CPU prompt/plan mismatch')
    require(len(row.get('cases', [])) == 48 and len(row.get('original_case_ids', [])) == 48
            and len(set(row['original_case_ids'])) == 48
            and [c['id'] for c in row['cases']] == row['original_case_ids'], 'CPU panel identity mismatch')
    expected = dict(original_bundle_unchanged=True, cases_dropped=False, final_evaluated=False,
                    original_partition_and_final_reservations_unchanged=True,
                    scientific_gates_changed=False, model_outcomes_used=False)
    require(all(row.get(k) is v for k, v in expected.items()), 'CPU preservation invariants failed')
    return row


def validate_cpu(directory, deployment_sha):
    directory = Path(directory)
    require(directory.parent == Path(ROOT) / 'runs'
            and directory.name.startswith('nq-prompt-v002-lily-cpu-preflight-'), 'invalid CPU attempt path')
    status = json.loads((directory / 'supervisor-status.json').read_text())
    require(status.get('stage') == 'completed' and status.get('returncode') == 0, 'CPU supervisor incomplete')
    receipt = json.loads((directory / 'result/worker-receipt.json').read_text())
    expected = dict(status='completed', stage='cpu-preflight', deployment_sha256=deployment_sha,
                    binding_sha256=BINDING_SHA, prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA,
                    models_loaded=False, source_weights_loaded=False, cuda_initialized=False)
    require(all(receipt.get(k) == v for k, v in expected.items()), 'CPU receipt binding mismatch')
    path = directory / 'result/derivation/derivation.json'
    row = validate_derivation(bound_json(path, receipt['derivation_sha256']))
    original = bound_json(directory / 'result/original-preflight.json', receipt['original_preflight_sha256'])
    require(original.get('passed') is True and original.get('models_loaded') is False
            and original.get('source_weights_loaded') is False and original.get('cuda_initialized') is False,
            'original CPU preflight failed')
    return path, receipt['derivation_sha256'], row, original


def run_worker(bundle, deployment_sha, stage, directory, cpu_directory=None):
    output = Path(directory) / 'result'
    output.mkdir(exist_ok=False)
    state = dict(status='checking', stage=stage, deployment_sha256=deployment_sha,
                 prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, binding_sha256=BINDING_SHA,
                 models_loaded=False, source_weights_loaded=False, started=time.time())
    write_json(output / 'worker-receipt.json', state, True)
    try:
        require(stage in LIMITS and os.environ.get('CUDA_VISIBLE_DEVICES') == ('' if stage == 'cpu-preflight' else '0,1'), 'GPU visibility/stage mismatch')
        verify_deployment(bundle, deployment_sha)
        n = native()
        binding = check_binding(n)
        n.verify_assets(binding, PRIOR)
        require(not any(name in sys.modules for name in ('contracts', 'harness')), 'fresh worker/core imports required')
        variant = load_module(Path(bundle) / 'nq-native-prompt-v002/prompt_variant.py',
                              FILES['nq-native-prompt-v002/prompt_variant.py'], 'nq_prompt_variant')
        import torch
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('high')
        original_runtime, original_preflight = n.tokenizer_preflight(binding, PRIOR)
        require(original_preflight['cuda_initialized'] is False, 'tokenizer preparation initialized CUDA')
        write_json(output / 'original-preflight.json', original_preflight, True)
        state['original_preflight_sha256'] = sha(output / 'original-preflight.json')
        runtime = variant.cpu_runtime(binding['production_dir'], Path(PRIOR) / 'scoring',
                                      original_runtime['source_tokenizer'], original_runtime['target_tokenizer'])
        if stage == 'cpu-preflight':
            row = variant.derive_manifest(binding['manifest_path'], runtime, output / 'derivation')
            validate_derivation(row)
            require(not torch.cuda.is_initialized(), 'CPU derivation initialized CUDA')
            state.update(derivation_sha256=sha(output / 'derivation/derivation.json'), cuda_initialized=False)
        else:
            require(cpu_directory is not None, 'GPU requires CPU derivation')
            derivation_path, derivation_sha, previous, previous_original = validate_cpu(cpu_directory, deployment_sha)
            require(previous_original == original_preflight, 'original framing/tokenizer evidence changed')
            # Re-derive before model loading as well as the unchanged runner's own check.
            actual, _ = variant.derivation(binding['manifest_path'], runtime)
            require(actual == previous, 'prompt derivation differs from CPU receipt')
            require(torch.cuda.device_count() == 2, 'exact physical GPUs0/1 required')
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(n.TARGET, local_files_only=True,
                dtype=torch.bfloat16, device_map={'': 'cuda:1'}, attn_implementation='sdpa')
            state['models_loaded'] = True
            write_json(output / 'worker-receipt.json', state)
            runtime, lm = variant.h.bind_loaded_runtime(binding['production_dir'], Path(PRIOR) / 'scoring',
                runtime['source_tokenizer'], runtime['target_tokenizer'], model)
            require(variant.h.frozen_evidence(lm)['devices'] == ['cuda:1'], 'receiver placement changed')
            report = variant.run_manifest(binding['manifest_path'], derivation_path, derivation_sha,
                                          runtime, lm, output / 'panel')
            state.update(derivation_sha256=derivation_sha, native_dev_gates_passed=report['all_native_dev_gates_passed'])
        state.update(status='completed', finished=time.time(), scientific_transfer_success=False)
        write_json(output / 'worker-receipt.json', state)
        return state
    except BaseException:
        state.update(status='failed', error=traceback.format_exc(), finished=time.time(), scientific_transfer_success=False)
        try:
            write_json(output / 'worker-receipt.json', state)
        except Exception:
            pass
        raise


def admit(bundle, deployment_sha, stage, attempt, cpu_directory=None):
    bundle = Path(bundle)
    verify_deployment(bundle, deployment_sha)
    require(stage in LIMITS, 'unsupported stage')
    require(Path(attempt).name == attempt and attempt.startswith('nq-prompt-v002-lily-' + stage + '-'), 'invalid attempt')
    n = native()
    check_binding(n)
    g, base, _ = n.helpers(PRIOR)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation=stage, attempt=attempt, deployment_sha256=deployment_sha,
                   binding_sha256=BINDING_SHA, prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA)
    write_json(directory / 'launch-receipt.json', receipt, True)
    fds = []
    try:
        write_json(Path(ROOT) / (VERSION + '-' + stage + '-intent.json'), receipt, True)
        if stage == 'gpu':
            require(cpu_directory is not None, 'GPU requires completed CPU derivation')
            path, digest, _, _ = validate_cpu(cpu_directory, deployment_sha)
            receipt.update(derivation_path=str(path), derivation_sha256=digest)
            locks = [Path(ROOT) / 'campaign-supervisor.lock', Path(ROOT) / 'source64-resource.lock',
                     Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
            fds = base['acquire_locks'](locks)
            receipt['gpu_admission'] = base['verify_empty_gpus']()
            require(g.mem_available() >= g.MIN_AVAILABLE, 'less than 48GiB host RAM available')
            receipt['locks'] = list(map(str, locks))
        command = [ROOT + '/runtime/bin/python', '-u', str(bundle / 'operate_prompt_lily.py'), '_worker',
                   '--deployment-sha256', deployment_sha, '--stage', stage, '--directory', str(directory)]
        if cpu_directory is not None:
            command += ['--cpu-directory', str(cpu_directory)]
        supervisor = ['/usr/bin/python3', str(bundle / 'operate_prompt_lily.py'), '_supervise', '--directory', str(directory),
                      '--descriptors', json.dumps(fds), '--command', json.dumps(command), '--stage', stage]
        receipt.update(stage='admitted', worker_command=command, supervisor_command=supervisor, limits=LIMITS[stage])
        write_json(directory / 'launch-receipt.json', receipt)
        with (directory / 'supervisor.log').open('x') as log:
            process = subprocess.Popen(supervisor, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True, pass_fds=tuple(fds))
        receipt.update(stage='supervisor-started', supervisor_pid=process.pid)
        write_json(directory / 'launch-receipt.json', receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc())
        write_json(directory / 'launch-receipt.json', receipt)
        raise
    finally:
        for fd in fds:
            os.close(fd)  # Inherited lock ownership; never explicitly unlock.


def supervise(bundle, directory, descriptors, command, stage):
    require(stage in LIMITS, 'unsupported supervisor stage')
    n = native()
    g, _, _ = n.helpers(PRIOR)
    seconds, rss = LIMITS[stage]
    return g.supervise(directory, descriptors, command, stage, seconds=seconds, rss_limit=rss)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    pack = sub.add_parser('package')
    pack.add_argument('--campaign', required=True)
    pack.add_argument('--output', required=True)
    deploy = sub.add_parser('install')
    for name in ('archive', 'archive-sha256', 'deployment-sha256'):
        deploy.add_argument('--' + name, required=True)
    launch = sub.add_parser('admit')
    for name in ('deployment-sha256', 'stage', 'attempt'):
        launch.add_argument('--' + name, required=True)
    launch.add_argument('--cpu-directory')
    work = sub.add_parser('_worker')
    for name in ('deployment-sha256', 'stage', 'directory'):
        work.add_argument('--' + name, required=True)
    work.add_argument('--cpu-directory')
    supervisor = sub.add_parser('_supervise')
    for name in ('directory', 'descriptors', 'command', 'stage'):
        supervisor.add_argument('--' + name, required=True)
    args = p.parse_args(argv)
    bundle = Path(__file__).resolve().parent
    if args.action == 'package':
        result = package(args.campaign, args.output)
    elif args.action == 'install':
        result = install(args.archive, args.archive_sha256, args.deployment_sha256, ROOT + '/' + VERSION)
    elif args.action == 'admit':
        result = admit(bundle, args.deployment_sha256, args.stage, args.attempt, args.cpu_directory)
    elif args.action == '_worker':
        result = run_worker(bundle, args.deployment_sha256, args.stage, args.directory, args.cpu_directory)
    else:
        result = supervise(bundle, args.directory, json.loads(args.descriptors), json.loads(args.command), args.stage)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
