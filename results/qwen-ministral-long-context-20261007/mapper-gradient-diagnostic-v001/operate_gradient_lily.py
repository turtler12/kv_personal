"""Local packaging / explicitly invoked remote admission; never initiates SSH."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
VERSION = 'mapper-gradient-diagnostic-v001'
HOST = 'ubuntu@68.209.73.165'
BASE_SHA = 'ea0f09394794c74d5c6c3638237fa0919815409898aeb7e208e578ca68cea4cc'
NATIVE_BINDING_SHA = 'f4787019b012b8e75421ef405433cb8e1a895f0c3d93159ebf99feb8a16f8ea2'
CHECKPOINT = ROOT + '/runs/train-v004-lily-joint256-fresh-20261014T030119816768Z/result/best.pt'
CHECKPOINT_SHA = '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a'
CORE = {
    'worker.py': '984045b693eb6b35445c6186c2122b43a9a891919479505b8176b31179de0f0c',
    'diagnostic.py': '5c23a615820f486a2e3d7a2c60d002e0bc26fe21c2ec4b6f0c4159d15356e9f3',
    'protocol.json': '6b62d150ad14e758991487f5960d6ac141d3a1620be0dc797d0c63da44afc931',
}
PAYLOAD_NAMES = set(CORE) | {'operate_gradient_lily.py', 'helpers.json'}
MIN_AVAILABLE = 48 * 1024**3
MAX_RSS = 64 * 1024**3
HARD_SECONDS = 1800


def sha_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value, exclusive=False):
    path = Path(path)
    temporary = path if exclusive else path.with_name(path.name + '.tmp')
    with temporary.open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        temporary.replace(path)


def read_bound(path, expected):
    if sha_file(path) != expected:
        raise ValueError('hash mismatch: ' + str(path))
    return json.loads(Path(path).read_text())


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package(here, output):
    here = Path(here)
    base_path = here.parent / 'launch_transfer_lily.py'
    if sha_file(base_path) != BASE_SHA:
        raise ValueError('reviewed admission helper changed')
    base = import_file(base_path, 'gradient_base_launcher')
    native_path = here.parent / 'native-reconstruction-diagnostic-v001/bindings.py'
    if sha_file(native_path) != NATIVE_BINDING_SHA:
        raise ValueError('reviewed runtime fingerprint helper changed')
    native = import_file(native_path, 'gradient_native_bindings')
    admission, _ = base.remote_sources()
    ending = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    if not admission.endswith(ending):
        raise ValueError('admission helper shape changed')
    helpers = dict(base_sha256=BASE_SHA, native_binding_sha256=sha_file(native_path),
                   admission_source=admission[:-len(ending)],
                   fingerprint_source=inspect.getsource(native.runtime_fingerprint),
                   fingerprint_packages=list(native.PACKAGES))
    payload = {name: (here / name).read_bytes() for name in set(CORE) | {'operate_gradient_lily.py'}}
    if any(hashlib.sha256(payload[name]).hexdigest() != expected for name, expected in CORE.items()):
        raise ValueError('reviewed core changed')
    payload['helpers.json'] = (json.dumps(helpers, indent=2) + '\n').encode()
    manifest = dict(version=VERSION, host=HOST, directory=ROOT + '/' + VERSION,
                    files={name: hashlib.sha256(value).hexdigest() for name, value in payload.items()})
    payload['deployment.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    with Path(output).open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w') as archive:
            for name, value in sorted(payload.items()):
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode, entry.mtime = len(value), 0o600, 0
                archive.addfile(entry, io.BytesIO(value))
    return dict(archive=str(output), archive_sha256=sha_file(output),
                deployment_sha256=hashlib.sha256(payload['deployment.json']).hexdigest(), manifest=manifest)


def install(archive, expected_sha, destination):
    """Fresh exact allowlist extraction; never overwrite or extract archive paths."""
    if sha_file(archive) != expected_sha:
        raise ValueError('archive hash mismatch')
    destination = Path(destination)
    if str(destination) != ROOT + '/' + VERSION:
        raise ValueError('deployment destination is fixed')
    with tarfile.open(archive) as package:
        members = package.getmembers()
        if len(members) != len(PAYLOAD_NAMES) + 1 or {m.name for m in members} != PAYLOAD_NAMES | {'deployment.json'}:
            raise ValueError('archive allowlist mismatch')
        if any(not m.isfile() or m.size > 8 * 1024**2 for m in members):
            raise ValueError('archive member is not a bounded ordinary file')
        payload = {m.name: package.extractfile(m).read() for m in members}
    manifest = json.loads(payload['deployment.json'])
    if manifest.get('host') != HOST or manifest.get('version') != VERSION or manifest.get('directory') != str(destination):
        raise ValueError('wrong deployment identity')
    if set(manifest.get('files', {})) != PAYLOAD_NAMES:
        raise ValueError('deployment manifest allowlist mismatch')
    for name, expected in manifest['files'].items():
        if hashlib.sha256(payload[name]).hexdigest() != expected or (name in CORE and expected != CORE[name]):
            raise ValueError('deployment content mismatch: ' + name)
    destination.mkdir(exist_ok=False)
    for name, value in payload.items():
        with (destination / name).open('xb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
    return manifest


def verify_deployment(bundle, expected_sha):
    bundle = Path(bundle)
    if str(bundle) != ROOT + '/' + VERSION:
        raise ValueError('unexpected deployed bundle path')
    manifest = read_bound(bundle / 'deployment.json', expected_sha)
    if manifest.get('host') != HOST or manifest.get('version') != VERSION or manifest.get('directory') != str(bundle) or set(manifest['files']) != PAYLOAD_NAMES:
        raise ValueError('deployment identity mismatch')
    for name, expected in manifest['files'].items():
        if sha_file(bundle / name) != expected or (name in CORE and expected != CORE[name]):
            raise ValueError('deployed payload changed: ' + name)
    return manifest


def helper_namespace(bundle):
    helpers = json.loads((Path(bundle) / 'helpers.json').read_text())
    if helpers['base_sha256'] != BASE_SHA or helpers['native_binding_sha256'] != NATIVE_BINDING_SHA:
        raise ValueError('wrong admitted helper provenance')
    namespace = {'__name__': 'gradient_admission_helpers'}
    exec(helpers['admission_source'], namespace)
    return namespace, helpers


def snapshot_files(directory):
    root = Path(directory)
    files = {str(p.relative_to(root)): sha_file(p) for p in sorted(root.rglob('*')) if p.is_file()}
    if 'config.json' not in files or not any(name.endswith('.safetensors') for name in files):
        raise ValueError('model snapshot missing configuration/weights')
    return files


def make_bindings(bundle, destination):
    """CPU-only inventory; run with the actual campaign runtime interpreter."""
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('binding generation requires empty CUDA_VISIBLE_DEVICES')
    if Path(sys.executable).resolve() != Path(ROOT + '/runtime/bin/python').resolve():
        raise ValueError('use campaign runtime for fingerprint generation')
    base, helpers = helper_namespace(bundle)
    namespace = {'importlib': importlib, 'Path': Path, 'sha_file': sha_file,
                 'PACKAGES': tuple(helpers['fingerprint_packages'])}
    exec(helpers['fingerprint_source'], namespace)
    fingerprint = namespace['runtime_fingerprint']()
    runtime_files = {}
    for package_name, files in fingerprint['executable_files'].items():
        distribution = importlib.metadata.distribution(package_name)
        for path, digest in files.items():
            runtime_files[str(Path(distribution.locate_file(path)).resolve())] = digest
    if sha_file(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError('common starting checkpoint changed')
    import torch
    import transformers
    binding = dict(root=ROOT, production_dir=ROOT + '/src-v007', checkpoint=CHECKPOINT,
                   source_path=base['SOURCE'], target_path=base['TARGET'],
                   source_files=snapshot_files(base['SOURCE']), target_files=snapshot_files(base['TARGET']),
                   python_sha256=sha_file(sys.executable), torch_version=str(torch.__version__),
                   transformers_version=transformers.__version__, runtime_files=runtime_files,
                   runtime_fingerprint=fingerprint, wall_seconds=HARD_SECONDS,
                   target_path_json_sha256=sha_file(ROOT + '/target-path.json'))
    write_json(destination, binding, exclusive=True)
    return dict(path=str(destination), sha256=sha_file(destination))


def mem_available(path='/proc/meminfo'):
    for line in Path(path).read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable; fail closed')


def group_rss(pgid, proc_root='/proc'):
    """Sum resident bytes only for the newly created worker process group."""
    total = 0
    page = os.sysconf('SC_PAGE_SIZE')
    for directory in Path(proc_root).iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid:
                total += max(0, int(fields[21])) * page
        except FileNotFoundError:
            continue
    return total


def kill_worker_group(worker):
    if worker.pid == os.getpgrp():
        raise RuntimeError('refusing to signal supervisor group')
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    worker.wait()


def supervise(directory, descriptors, command, mode, seconds=HARD_SECONDS, rss_limit=MAX_RSS, poll=.25, rss_reader=group_rss):
    """Hard external wall/RSS monitor; locks stay inherited until worker death."""
    directory = Path(directory)
    state = dict(stage='starting', supervisor_pid=os.getpid(), command=command, mode=mode,
                 hard_wall_seconds=seconds, max_group_rss_bytes=rss_limit, started=time.time())
    worker = None
    start = time.monotonic()
    try:
        with (directory / 'worker.log').open('x') as log:
            worker = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True, close_fds=True, pass_fds=tuple(descriptors),
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES='0,1' if mode == 'gpu' else '',
                                               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false'))
        state.update(stage='running', worker_pid=worker.pid, worker_pgid=worker.pid)
        write_json(directory / 'supervisor-status.json', state)
        peak = 0
        reason = None
        while worker.poll() is None:
            elapsed = time.monotonic() - start
            rss = rss_reader(worker.pid)
            peak = max(peak, rss)
            if elapsed >= seconds:
                reason = 'hard-wall-timeout'
            elif rss > rss_limit:
                reason = 'worker-group-rss-limit'
            if reason:
                kill_worker_group(worker)
                break
            time.sleep(min(poll, max(0., seconds - elapsed)))
        # Reap/kill only this worker's process group, including leftover descendants.
        kill_worker_group(worker)
        state.update(stage='completed' if worker.returncode == 0 and reason is None else 'failed',
                     returncode=worker.returncode, reason=reason, peak_group_rss_bytes=peak,
                     elapsed_seconds=time.monotonic() - start, scientific_success=False)
    except BaseException:
        state.update(stage='failed', error=traceback.format_exc(), scientific_success=False)
        if worker is not None:
            kill_worker_group(worker)
        raise
    finally:
        write_json(directory / 'supervisor-status.json', state)
        for descriptor in descriptors:
            os.close(descriptor)  # no LOCK_UN: inherited open-description ownership
    return state


def validate_cpu_receipt(cpu_directory, binding):
    cpu_directory = Path(cpu_directory)
    status = json.loads((cpu_directory / 'supervisor-status.json').read_text())
    receipt = json.loads((cpu_directory / 'result/worker-receipt.json').read_text())
    preflight = cpu_directory / 'result/cpu-preflight.json'
    row = json.loads(preflight.read_text())
    if status.get('stage') != 'completed' or status.get('returncode') != 0 or receipt.get('mode') != 'cpu-preflight':
        raise ValueError('CPU preflight did not complete')
    if receipt['bindings_sha256'] != sha_file(binding) or receipt['protocol_sha256'] != CORE['protocol.json']:
        raise ValueError('CPU preflight binding changed')
    if row['bindings_sha256'] != receipt['bindings_sha256'] or row['protocol_sha256'] != CORE['protocol.json'] or len(row['rows']) != 12 or row.get('models_loaded') is not False or row.get('cuda_used') is not False:
        raise ValueError('invalid CPU preflight evidence')
    return preflight


def admit(bundle, deployment_sha, mode, binding_path, binding_sha, attempt, cpu_directory=None):
    verify_deployment(bundle, deployment_sha)
    if mode not in ('cpu-preflight', 'gpu'):
        raise ValueError('invalid mode')
    if not attempt.startswith('mapper-gradient-v001-lily-' + mode + '-') or Path(attempt).name != attempt:
        raise ValueError('invalid attempt name')
    binding = read_bound(binding_path, binding_sha)
    base, _ = helper_namespace(bundle)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(attempt=attempt, mode=mode, stage='checking', host=HOST,
                   deployment_sha256=deployment_sha, original_bindings_sha256=binding_sha,
                   supervisor_pid=None, time=time.time())
    write_json(directory / 'launch-receipt.json', receipt, exclusive=True)
    descriptors = []
    try:
        # An immutable mode intent blocks blind retries even if transport is lost.
        write_json(Path(ROOT) / (VERSION + '-' + mode + '-intent.json'), receipt, exclusive=True)
        if mode == 'gpu':
            if cpu_directory is None:
                raise ValueError('GPU requires prior completed CPU preflight')
            preflight = validate_cpu_receipt(cpu_directory, binding_path)
            binding = dict(binding, cpu_preflight=str(preflight), cpu_preflight_sha256=sha_file(preflight))
            binding_path = directory / 'gpu-bindings.json'
            write_json(binding_path, binding, exclusive=True)
            binding_sha = sha_file(binding_path)
            paths = [Path(ROOT) / 'campaign-supervisor.lock', Path(ROOT) / 'source64-resource.lock',
                     Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
            descriptors = base['acquire_locks'](paths)
            receipt['gpu_admission'] = base['verify_empty_gpus']()
            available = mem_available()
            if available < MIN_AVAILABLE:
                raise RuntimeError('MemAvailable below 48GiB; refusing GPU admission')
            receipt.update(locks=[str(path) for path in paths], mem_available_bytes=available)
        command = [ROOT + '/runtime/bin/python', '-u', str(Path(bundle) / 'worker.py'), mode,
                   '--bindings', str(binding_path), '--bindings-sha256', binding_sha,
                   '--protocol-sha256', CORE['protocol.json'], '--output', str(directory / 'result')]
        supervisor_command = ['/usr/bin/python3', str(Path(bundle) / 'operate_gradient_lily.py'), '_supervise',
                              '--directory', str(directory), '--descriptors', json.dumps(descriptors),
                              '--command', json.dumps(command), '--mode', mode]
        receipt.update(stage='admitted', worker_command=command, bindings_sha256=binding_sha)
        write_json(directory / 'launch-receipt.json', receipt)
        with (directory / 'supervisor.log').open('x') as log:
            parent = subprocess.Popen(supervisor_command, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
                                      pass_fds=tuple(descriptors))
        receipt.update(stage='supervisor-started', supervisor_pid=parent.pid, time=time.time())
        write_json(directory / 'launch-receipt.json', receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc(), time=time.time())
        write_json(directory / 'launch-receipt.json', receipt)
        raise
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    prepare = sub.add_parser('package')
    prepare.add_argument('--output', required=True)
    deploy = sub.add_parser('install')
    deploy.add_argument('--archive', required=True)
    deploy.add_argument('--archive-sha256', required=True)
    bind = sub.add_parser('bind')
    bind.add_argument('--deployment-sha256', required=True)
    bind.add_argument('--output', required=True)
    launch = sub.add_parser('admit')
    for name in ('deployment-sha256', 'binding', 'binding-sha256', 'attempt', 'mode'):
        launch.add_argument('--' + name, required=True)
    launch.add_argument('--cpu-directory')
    supervisor = sub.add_parser('_supervise')
    for name in ('directory', 'descriptors', 'command', 'mode'):
        supervisor.add_argument('--' + name, required=True)
    args = parser.parse_args(argv)
    here = Path(__file__).resolve().parent
    if args.action == 'package':
        result = package(here, args.output)
    elif args.action == 'install':
        result = install(args.archive, args.archive_sha256, ROOT + '/' + VERSION)
    elif args.action == 'bind':
        verify_deployment(here, args.deployment_sha256)
        result = make_bindings(here, args.output)
    elif args.action == 'admit':
        result = admit(here, args.deployment_sha256, args.mode, args.binding, args.binding_sha256, args.attempt, args.cpu_directory)
    else:
        result = supervise(args.directory, json.loads(args.descriptors), json.loads(args.command), args.mode)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
