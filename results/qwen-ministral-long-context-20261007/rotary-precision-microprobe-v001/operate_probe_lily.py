"""Immutable bounded no-model-weights rotary precision microprobe admission.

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
VERSION = 'rotary-precision-microprobe-v001-deployment-v002'
PRIOR = ROOT + '/nq-native-operator-v002'
PRIOR_DEPLOYMENT_SHA = '0b9e6f84968ab63beca5925c66c2184a9dc8610a1915c549fe33add42352e5ec'
NATIVE_SHA = '536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
BINDING = ROOT + '/runs/nq-native-v001-lily-bind-v002-20261014T082439814280Z/cpu-bindings.json'
BINDING_SHA = '0ffb3d80a5f513d66526468a8274f2cf9bb9bd4382681ccda1f32715a4738939'
PLAN = 'ROTARY-PRECISION-MICROPROBE-V001-PLAN.md'
WORKER_SHA = 'bd29ce3111647d84320785791464d8fe59e9e0ab817a82d394a855f338a1382f'
FILES = {
    'worker.py': WORKER_SHA,
    'design.json': '54c173d029919be58672b925be59581f3249b599ae426bae24698ebb4ecf472f',
    PLAN: '9be15e2fb3ac28b2b6e7f760b8038cd80e860c517dbf7555585b2084494f37f5',
}
SOURCES = {'worker.py': 'rotary-precision-microprobe-v001/worker.py',
           'design.json': 'rotary-precision-microprobe-v001/design.json'}
LIMITS = {'gpu': (120, 4 * 1024**3)}
SCOPE = dict(models_loaded=False, source_weights_loaded=False, training_updates=0,
    final_evaluated=False, native_gate_attempt=False, scientific_transfer_success=False,
    no_model_weights=True, rotary_only=True)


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
    require(len(FILES['worker.py']) == 64, 'reviewed worker freeze pending')
    payload = {name: (campaign / SOURCES.get(name, name)).read_bytes() for name in FILES}
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in FILES.items()), 'frozen worker/design/plan changed')
    payload['operate_probe_lily.py'] = Path(__file__).read_bytes()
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
    require(set(manifest['files']) == set(FILES) | {'operate_probe_lily.py'}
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
        names = set(FILES) | {'operate_probe_lily.py', 'deployment.json'}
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


def bound_config(path, expected):
    """Allow only the standard HF snapshot config link into this model's blobs."""
    path = Path(path)
    if not path.is_symlink():
        return bound_json(path, expected)
    require(path.name == 'config.json' and path.parent.parent.name == 'snapshots',
            'unexpected config snapshot symlink location')
    blob_directory = path.parent.parent.parent / 'blobs'
    require(blob_directory.is_dir() and not blob_directory.is_symlink(), 'config model blobs directory is not regular')
    blobs = blob_directory.resolve(strict=True)
    resolved = path.resolve(strict=True)
    require(blobs.is_dir() and resolved.parent == blobs and resolved.is_file()
            and not resolved.is_symlink(), 'config symlink escapes model cache blobs')
    require(sha(resolved) == expected, 'config blob bytes changed')
    return json.loads(resolved.read_text())


def design_inputs(bundle):
    design = bound_json(Path(bundle) / 'design.json', FILES['design.json'])
    require(design['plan_sha256'] == FILES[PLAN], 'design plan identity mismatch')
    require(design['max_wall_seconds'] == 120 and design['max_group_rss_bytes'] == 4 * 1024**3
            and design['max_cuda_allocated_bytes'] == 1024**3 and design['max_artifact_bytes'] == 512 * 1024**2,
            'microprobe resource limits changed')
    require(design['scope'] == 'rotary_only_no_model_weights' and design['policies'] == ['high', 'highest']
            and design['repeats'] == 2 and design['prefix_length'] == 32557 and design['suffix_length'] == 57
            and design['decode_count'] == 9 and design['cuda_device'] == 'cuda:1'
            and design['cuda_visible_devices'] == '0,1', 'microprobe scope/positions changed')
    bound_config(design['config_path'], design['config_sha256'])
    derivation = bound_json(design['derivation_path'], design['derivation_sha256'])
    require(derivation.get('status') == 'complete' and derivation.get('split') == 'dev'
            and derivation.get('models_loaded') is False and derivation.get('source_weights_loaded') is False
            and derivation.get('cuda_initialized') is False and derivation.get('failures') == [],
            'CPU prerequisite derivation incomplete')
    cpu = Path(design['derivation_path']).parent.parent
    supervisor = json.loads((cpu / 'supervisor-status.json').read_text())
    require(supervisor.get('stage') == 'completed' and supervisor.get('returncode') == 0,
            'CPU prerequisite supervisor incomplete')
    worker = json.loads((cpu / 'result/worker-receipt.json').read_text())
    require(worker.get('status') == 'completed' and worker.get('stage') == 'cpu-preflight'
            and worker.get('derivation_sha256') == design['derivation_sha256']
            and worker.get('binding_sha256') == BINDING_SHA
            and worker.get('models_loaded') is False and worker.get('source_weights_loaded') is False
            and worker.get('cuda_initialized') is False, 'CPU prerequisite worker incomplete')
    selected = [r for r in derivation['cases'] if r['id'] == design['case_id']]
    require(len(selected) == 1, 'exact CPU case required')
    row = selected[0]
    inputs = row['inputs']
    require(row['case_sha256'] == design['case_sha256'] and inputs['case_id'] == design['case_id']
            and inputs['case_sha256'] == design['case_sha256'], 'CPU case identity changed')
    require(len(inputs['prefix_ids']) == design['prefix_length']
            and len(inputs['suffix_ids']) == design['suffix_length']
            and len(inputs['answer_ids']) == design['decode_count'] - 1, 'CPU case lengths changed')
    evidence = dict(design_sha256=FILES['design.json'], config_sha256=design['config_sha256'],
        derivation_sha256=design['derivation_sha256'], case_id=design['case_id'], case_sha256=design['case_sha256'],
        prefix_length=len(inputs['prefix_ids']), suffix_length=len(inputs['suffix_ids']),
        answer_length=len(inputs['answer_ids']), gold_token_values_used=False,
        cpu_supervisor_sha256=sha(cpu / 'supervisor-status.json'), cpu_worker_sha256=sha(cpu / 'result/worker-receipt.json'))
    return design, evidence


def verify_runtime(binding, n, design):
    """Verify executable packages and rotary config only; never hash model shards."""
    _, _, metadata = n.helpers(PRIOR)
    prior = bound_json(binding['prior_asset_binding']['path'], binding['prior_asset_binding']['sha256'])
    for key in ('python_sha256', 'torch_version', 'transformers_version', 'runtime_files', 'runtime_fingerprint'):
        require(prior[key] == binding[key], 'runtime binding inventory mismatch: ' + key)
    require(Path(sys.executable).resolve() == Path(ROOT + '/runtime/bin/python').resolve(), 'wrong runtime interpreter')
    require(sha(sys.executable) == binding['python_sha256'], 'runtime executable changed')
    import importlib.metadata
    namespace = dict(importlib=importlib, Path=Path, sha_file=sha,
                     PACKAGES=tuple(metadata['fingerprint_packages']))
    exec(metadata['fingerprint_source'], namespace)
    require(namespace['runtime_fingerprint']() == binding['runtime_fingerprint'], 'runtime package fingerprint changed')
    require(importlib.metadata.version('torch') == binding['torch_version']
            and importlib.metadata.version('transformers') == binding['transformers_version'], 'runtime versions changed')
    paths = [path for path in binding['runtime_files']
             if path.endswith('/transformers/models/ministral3/modeling_ministral3.py')]
    require(len(paths) == 1 and binding['runtime_files'][paths[0]] == design['module_sha256']
            and sha(paths[0]) == design['module_sha256'], 'rotary implementation changed')
    require(binding['target_path'] + '/config.json' == design['config_path']
            and binding['target_files']['config.json'] == design['config_sha256'], 'target config binding changed')
    return dict(python_sha256=binding['python_sha256'], torch_version=binding['torch_version'],
        transformers_version=binding['transformers_version'], rotary_module_path=paths[0],
        rotary_module_sha256=design['module_sha256'], runtime_fingerprint_verified=True,
        model_weight_files_read=False, model_weight_shards_hashed=False)


def admit(bundle, deployment_sha, attempt):
    bundle = Path(bundle)
    verify_deployment(bundle, deployment_sha)
    require(Path(attempt).name == attempt and attempt.startswith('rotary-precision-v001-lily-gpu-'), 'invalid fresh probe attempt')
    n = native()
    binding = check_binding(n)
    g, base, _ = n.helpers(PRIOR)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation='rotary-only-gpu', attempt=attempt,
        deployment_sha256=deployment_sha, binding_sha256=BINDING_SHA,
        prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, started=time.time(), **SCOPE)
    write_json(directory / 'launch-receipt.json', receipt, True)
    fds = []
    try:
        write_json(Path(ROOT) / (VERSION + '-gpu-intent.json'), receipt, True)
        design, receipt['cpu_prerequisite'] = design_inputs(bundle)
        receipt['runtime'] = verify_runtime(binding, n, design)
        write_json(directory / 'launch-receipt.json', receipt)
        locks = [Path(ROOT) / 'campaign-supervisor.lock', Path(ROOT) / 'source64-resource.lock',
                 Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
        fds = base['acquire_locks'](locks)
        receipt['gpu_admission'] = base['verify_empty_gpus']()
        require(g.mem_available() >= g.MIN_AVAILABLE, 'insufficient host memory for admission')
        receipt['locks'] = list(map(str, locks))
        command = [ROOT + '/runtime/bin/python', '-u', str(bundle / 'worker.py'),
                   '--design', str(bundle / 'design.json'), '--output', str(directory / 'result')]
        supervisor = ['/usr/bin/python3', str(bundle / 'operate_probe_lily.py'), '_supervise',
            '--directory', str(directory), '--descriptors', json.dumps(fds), '--command', json.dumps(command)]
        receipt.update(stage='admitted', worker_command=command, supervisor_command=supervisor, limits=LIMITS['gpu'])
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
    seconds, rss = LIMITS['gpu']
    return g.supervise(directory, descriptors, command, 'gpu', seconds=seconds, rss_limit=rss)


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
    else:
        result = supervise(args.directory, json.loads(args.descriptors), json.loads(args.command))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
