"""Bounded target-only gold-assisted support-oracle DEV48 GPU admission.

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
VERSION = 'nq-support-oracle-gpu-v001-deployment-v001'
PRIOR = ROOT + '/nq-native-operator-v002'
PRIOR_DEPLOYMENT_SHA = '0b9e6f84968ab63beca5925c66c2184a9dc8610a1915c549fe33add42352e5ec'
NATIVE_SHA = '536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
BINDING = ROOT + '/runs/nq-native-v001-lily-bind-v002-20261014T082439814280Z/cpu-bindings.json'
BINDING_SHA = '0ffb3d80a5f513d66526468a8274f2cf9bb9bd4382681ccda1f32715a4738939'
PLAN = 'NQ-SUPPORT-ORACLE-GPU-V001-PLAN.md'
DESIGN = 'gpu-design-v001.json'
CORE_SHA = 'PENDING_REVIEW'
CPU_BUNDLE = ROOT + '/nq-support-oracle-cpu-v001-deployment-v001'
CPU_DEPLOYMENT_SHA = '400a70576ce2c8e38afa876e7a0f2e7857970bf3edb17dca409ac651f408cbc8'
CPU_ENTRY_SHA = '8e4e82add54d5e3fc8c9e4473e959f9e988e757b1f42c357bbe4f75ee4e74c32'
FILES = {
    'gpu_runner.py': CORE_SHA,
    DESIGN: 'b67f262ff9dfee3372ed18e8cd35b947b9e4bfe1caff1ced133d41620af5355d',
    PLAN: 'f218f0e100a883d31e48afa0e5779d5d021f5229377c60135c26bd6e201dc163',
}
SOURCES = {'gpu_runner.py': 'nq-support-oracle-v001/gpu_runner.py', DESIGN: 'nq-support-oracle-v001/gpu-design-v001.json'}
LIMITS = {'gpu': (2700, 64 * 1024**3)}
MAX_ALLOCATED = 65 * 1024**3
MAX_ARTIFACTS = 1024**3
SCOPE = dict(gold_assisted=True, benchmark_eligible=False, training_eligible=False,
    headroom_certification_eligible=False, final_eligible=False, scientific_transfer_success=False,
    original_budget_is_provenance_only=True, long_context_benchmark=False,
    selection_uses_model_outcomes=False, original_gates_changed=False, cases_dropped=False,
    source_weights_loaded=False, training_updates=0)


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
    require(len(FILES['gpu_runner.py']) == 64, 'reviewed GPU core freeze pending')
    payload = {name: (campaign / SOURCES.get(name, name)).read_bytes() for name in FILES}
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in FILES.items()), 'frozen prompt/core/plan changed')
    payload['operate_oracle_gpu_lily.py'] = Path(__file__).read_bytes()
    manifest = dict(version=VERSION, host=HOST, directory=ROOT + '/' + VERSION,
                    files={n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
                    prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, native_operator_sha256=NATIVE_SHA, scope=SCOPE,
                    binding_path=BINDING, binding_sha256=BINDING_SHA, limits=LIMITS,
                    cpu_bundle=CPU_BUNDLE, cpu_deployment_sha256=CPU_DEPLOYMENT_SHA, cpu_entry_sha256=CPU_ENTRY_SHA)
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
    require(set(manifest['files']) == set(FILES) | {'operate_oracle_gpu_lily.py'}
            and all(manifest['files'].get(n) == h for n, h in FILES.items()), 'payload identity mismatch')
    require(manifest.get('prior_deployment_sha256') == PRIOR_DEPLOYMENT_SHA
            and manifest.get('native_operator_sha256') == NATIVE_SHA
            and manifest.get('binding_path') == BINDING and manifest.get('binding_sha256') == BINDING_SHA
            and manifest.get('limits') == {k: list(v) for k, v in LIMITS.items()}
            and manifest.get('scope') == SCOPE and manifest.get('cpu_bundle') == CPU_BUNDLE
            and manifest.get('cpu_deployment_sha256') == CPU_DEPLOYMENT_SHA
            and manifest.get('cpu_entry_sha256') == CPU_ENTRY_SHA, 'dependency/limits mismatch')


def install(archive, archive_sha, deployment_sha, destination):
    require(str(destination) == ROOT + '/' + VERSION, 'fresh fixed destination required')
    require(sha(archive) == archive_sha, 'archive hash mismatch')
    with tarfile.open(archive) as source:
        members = source.getmembers()
        names = set(FILES) | {'operate_oracle_gpu_lily.py', 'deployment.json'}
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


def cpu_operator():
    cpu = load_module(Path(CPU_BUNDLE) / 'operate_oracle_cpu_lily.py', CPU_ENTRY_SHA, 'bound_oracle_cpu_operator')
    cpu.verify_deployment(CPU_BUNDLE, CPU_DEPLOYMENT_SHA)
    return cpu


def frozen_design(bundle):
    design = bound_json(Path(bundle) / DESIGN, FILES[DESIGN])
    require(design['plan_sha256'] == FILES[PLAN]
            and design['cpu_deployment_sha256'] == CPU_DEPLOYMENT_SHA
            and design['max_wall_seconds'] == 2700 and design['max_group_rss_bytes'] == 64 * 1024**3
            and design['max_cuda_allocated_bytes'] == MAX_ALLOCATED and design['max_artifact_bytes'] == MAX_ARTIFACTS,
            'design dependency/resource mismatch')
    require(design['target_device'] == 'cuda:1' and design['cuda_visible_devices'] == '0,1'
            and design['dtype'] == 'bfloat16' and design['attention_backend'] == 'sdpa'
            and design['max_new_tokens'] == 256 and design['arms'] == ['native', 'split_native', 'no_context'],
            'design execution contract mismatch')
    require(all(design.get(key) == value for key, value in SCOPE.items() if key in design), 'design oracle scope mismatch')
    return design


def validate_cpu(cpu, design):
    path = Path(design['cpu_preparation_path'])
    attempt = Path(ROOT) / 'runs' / design['cpu_attempt']
    require(path == attempt / 'result/preparation/preparation.json', 'unexpected CPU preparation path')
    row = cpu.validate_preparation(bound_json(path, design['cpu_preparation_sha256']))
    require(row['original_manifest_sha256'] == design['original_manifest_sha256']
            and row['original_case_ids'] == design['case_ids'], 'CPU panel identity differs from design')
    status = json.loads((attempt / 'supervisor-status.json').read_text())
    require(status.get('stage') == 'completed' and status.get('returncode') == 0, 'CPU supervisor incomplete')
    worker = json.loads((attempt / 'result/worker-receipt.json').read_text())
    expected = dict(status='completed', stage='cpu-preflight', deployment_sha256=CPU_DEPLOYMENT_SHA,
        binding_sha256=BINDING_SHA, prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA,
        preparation_sha256=design['cpu_preparation_sha256'], models_loaded=False,
        source_weights_loaded=False, cuda_initialized=False)
    require(all(worker.get(k) == v for k, v in expected.items()), 'CPU worker receipt differs')
    for case in row['cases']:
        for key in ('cases', 'fixtures', 'token_receipt'):
            item = case[key]
            relative = Path(item['path'])
            require(not relative.is_absolute() and '..' not in relative.parts, 'CPU artifact path escapes preparation')
            artifact = path.parent / relative
            require(not any(parent.is_symlink() for parent in [artifact, *artifact.parents]
                            if parent.is_relative_to(path.parent)), 'CPU artifact symlink')
            bound_json(artifact, item['sha256'])
    return row


def check_resources(output, torch):
    size = sum(path.stat().st_size for path in Path(output).rglob('*') if path.is_file())
    peaks = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
    require(size <= MAX_ARTIFACTS, '1GiB retained artifact limit exceeded')
    require(all(value <= MAX_ALLOCATED for value in peaks), '65GiB allocated CUDA limit exceeded')
    return dict(artifact_bytes=size, peak_allocated_bytes=peaks)


def run_worker(bundle, deployment_sha, directory):
    directory = Path(directory)
    output = directory / 'result'
    # The core creates result once and keeps rederived CPU evidence and panel together.
    require(not output.exists(), 'fresh GPU result directory required')
    state = dict(status='checking', operation='oracle-gpu', deployment_sha256=deployment_sha,
        cpu_deployment_sha256=CPU_DEPLOYMENT_SHA, binding_sha256=BINDING_SHA,
        models_loaded=False, cuda_initialized=False, started=time.time(), **SCOPE)
    receipt_path = directory / 'worker-receipt.json'
    write_json(receipt_path, state, True)
    try:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1', 'exact visible GPUs0/1 required')
        verify_deployment(bundle, deployment_sha)
        design = frozen_design(bundle)
        cpu = cpu_operator()
        validate_cpu(cpu, design)
        n = native()
        binding = check_binding(n)
        n.verify_assets(binding, PRIOR)
        import torch
        require(not torch.cuda.is_initialized(), 'CUDA initialized before CPU rederivation')
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('high')
        runtime = cpu.load_runtime(CPU_BUNDLE, binding, n)
        core = load_module(Path(bundle) / 'gpu_runner.py', FILES['gpu_runner.py'], 'support_oracle_gpu_core')
        prepared = core.prepare_panel(cpu, CPU_BUNDLE, binding, runtime,
                                      design['cpu_preparation_path'], output)
        require(not torch.cuda.is_initialized(), 'CPU rederivation initialized CUDA')
        state.update(status='cpu-rederived', cpu_preparation_sha256=design['cpu_preparation_sha256'])
        write_json(receipt_path, state)
        require(torch.cuda.device_count() == 2, 'exact physical GPUs0/1 required')
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(n.TARGET, local_files_only=True,
            dtype=torch.bfloat16, device_map={'': 'cuda:1'}, attn_implementation='sdpa')
        state.update(models_loaded=True, cuda_initialized=torch.cuda.is_initialized())
        write_json(receipt_path, state)
        harness = load_module(Path(CPU_BUNDLE) / 'nq-native-candidate-v001/harness.py',
                             cpu.FILES['nq-native-candidate-v001/harness.py'], 'oracle_gpu_harness')
        admitted_runtime, lm = harness.bind_loaded_runtime(binding['production_dir'], Path(PRIOR) / 'scoring',
            runtime['source_tokenizer'], runtime['target_tokenizer'], model)
        admitted_runtime['tokenizer_identity'] = runtime['tokenizer_identity']
        before = harness.frozen_evidence(lm)
        require(before['devices'] == ['cuda:1'], 'receiver placement changed')
        write_json(directory / 'frozen-before.json', before, True)
        check_resources(output, torch)
        report = core.run_panel(prepared, admitted_runtime, lm, harness, output)
        require(report.get('status') == 'complete' and report.get('cases') == 48, 'GPU core panel incomplete')
        state['panel_summary_sha256'] = sha(output / 'panel/dev-summary.json')
        after = harness.frozen_evidence(lm)
        require(before == after, 'receiver frozen evidence changed')
        write_json(directory / 'frozen-after.json', after, True)
        state.update(status='completed', finished=time.time(), resources=check_resources(output, torch))
        write_json(receipt_path, state)
        return state
    except BaseException:
        state.update(status='failed', error=traceback.format_exc(), finished=time.time())
        if 'torch' in sys.modules:
            state['cuda_initialized'] = sys.modules['torch'].cuda.is_initialized()
        write_json(receipt_path, state)
        raise


def admit(bundle, deployment_sha, attempt):
    bundle = Path(bundle)
    verify_deployment(bundle, deployment_sha)
    require(Path(attempt).name == attempt and attempt.startswith('nq-support-oracle-v001-lily-gpu-'), 'invalid GPU attempt')
    cpu = cpu_operator()
    design = frozen_design(bundle)
    n = native()
    check_binding(n)
    g, base, _ = n.helpers(PRIOR)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation='oracle-gpu', attempt=attempt,
        deployment_sha256=deployment_sha, cpu_deployment_sha256=CPU_DEPLOYMENT_SHA,
        binding_sha256=BINDING_SHA, **SCOPE)
    write_json(directory / 'launch-receipt.json', receipt, True)
    fds = []
    try:
        write_json(Path(ROOT) / (VERSION + '-gpu-intent.json'), receipt, True)
        validate_cpu(cpu, design)
        receipt['cpu_preparation_sha256'] = design['cpu_preparation_sha256']
        locks = [Path(ROOT) / 'campaign-supervisor.lock', Path(ROOT) / 'source64-resource.lock',
                 Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
        fds = base['acquire_locks'](locks)
        receipt['gpu_admission'] = base['verify_empty_gpus']()
        require(g.mem_available() >= g.MIN_AVAILABLE, 'insufficient host RAM available')
        receipt['locks'] = list(map(str, locks))
        command = [ROOT + '/runtime/bin/python', '-u', str(bundle / 'operate_oracle_gpu_lily.py'), '_worker',
                   '--deployment-sha256', deployment_sha, '--directory', str(directory)]
        supervisor = ['/usr/bin/python3', str(bundle / 'operate_oracle_gpu_lily.py'), '_supervise',
            '--directory', str(directory), '--descriptors', json.dumps(fds), '--command', json.dumps(command)]
        receipt.update(stage='admitted', worker_command=command, limits=LIMITS['gpu'])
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
            os.close(fd)


def supervise(directory, descriptors, command):
    n = native()
    g, _, _ = n.helpers(PRIOR)
    return g.supervise(directory, descriptors, command, 'gpu', seconds=2700, rss_limit=64 * 1024**3)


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
    for name in ('directory', 'descriptors', 'command'):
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
        result = supervise(args.directory, json.loads(args.descriptors), json.loads(args.command))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
