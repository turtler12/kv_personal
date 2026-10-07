"""Source-only immutable deployment and single launch for the 8K–32K extension."""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
SOURCE = 'context-extension-src-v1'
OUTPUT = 'context-extension-v1'
MACHINE_SHA = '02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251'
MANIFEST_SHA256: str | None = 'af8dea922885e04a458917f6b35c88ec7b98a52a166d2b8b578726b5fe80972f'
FILES = {'prepare_context_extension_v1.py', 'evaluate_context_extension_v1.py',
         'supervise_context_extension_v1.py', 'audit_context_extension_v1.py'}
LOCK_ENV = 'EXPANDED_FACTS_LOCK_FD'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def safe(relative: str) -> Path:
    path = ROOT / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts or path.resolve() != path:
        raise ValueError('unsafe or symlinked path')
    return path


def verify_sources() -> dict[str, Any]:
    manifest = safe(f'{SOURCE}/deployment-manifest.json')
    if sha(manifest) != MANIFEST_SHA256:
        raise ValueError('source manifest mismatch')
    value = json.loads(manifest.read_bytes())
    if (value.get('version') != SOURCE or set(value.get('files', {})) != FILES
            or {p.name for p in safe(SOURCE).iterdir()} != FILES | {'deployment-manifest.json'}
            or any(sha(safe(f'{SOURCE}/{name}')) != digest for name, digest in value['files'].items())):
        raise ValueError('source inventory or hash mismatch')
    return value


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    sys.dont_write_bytecode = True
    if (sha(Path('/etc/machine-id')) != MACHINE_SHA or not isinstance(MANIFEST_SHA256, str)
            or len(MANIFEST_SHA256) != 64):
        raise RuntimeError('wrong machine or unresolved manifest pin')
    phase = payload['phase']
    if phase not in {'deploy', 'launch'}:
        raise ValueError('only deploy or launch')
    with safe('h100-campaign.lock').open('a+') as lock:
        if os.fstat(lock.fileno()).st_ino != 26062851:
            raise RuntimeError('campaign lock inode changed')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if safe(OUTPUT).exists():
            raise FileExistsError('extension attempt already exists; never duplicate')
        if phase == 'deploy':
            reservation = safe(f'{SOURCE}-deployment-RESERVED.json')
            if any(path.exists() for path in (safe(SOURCE), reservation,
                    safe(f'{SOURCE}-deployment.json'), safe(f'{SOURCE}-deployment-FAILED.json'))):
                raise FileExistsError('source deployment already attempted')
            manifest_raw = base64.b64decode(payload['manifest'], validate=True)
            manifest = json.loads(manifest_raw)
            decoded = {name: base64.b64decode(raw, validate=True)
                       for name, raw in payload['files'].items()}
            if (hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
                    or manifest.get('version') != SOURCE or set(manifest.get('files', {})) != FILES
                    or set(decoded) != FILES or any(hashlib.sha256(raw).hexdigest()
                        != manifest['files'][name] for name, raw in decoded.items())):
                raise ValueError('source payload or manifest mismatch')
            for name, raw in decoded.items():
                compile(raw, name, 'exec')
            write_new(reservation, {'started': time.time(), 'manifest_sha256': MANIFEST_SHA256,
                                   'source_files': manifest['files']})
            try:
                safe(SOURCE).mkdir()
                for name, raw in decoded.items():
                    with safe(f'{SOURCE}/{name}').open('xb') as stream:
                        stream.write(raw)
                    safe(f'{SOURCE}/{name}').chmod(0o444)
                with safe(f'{SOURCE}/deployment-manifest.json').open('xb') as stream:
                    stream.write(manifest_raw)
                safe(f'{SOURCE}/deployment-manifest.json').chmod(0o444)
                binding = verify_sources()
                result = {'phase': phase, 'finished': time.time(), 'source': binding,
                          'manifest_sha256': MANIFEST_SHA256, 'lock_inode': 26062851}
                write_new(safe(f'{SOURCE}-deployment.json'), result)
                return result
            except Exception as error:
                write_new(safe(f'{SOURCE}-deployment-FAILED.json'),
                          {'error_type': type(error).__name__, 'finished': time.time()})
                raise
        binding = verify_sources()
        supervisor = safe(f'{SOURCE}/supervise_context_extension_v1.py')
        spec = importlib.util.spec_from_file_location('extension_supervisor', supervisor)
        if spec is None or spec.loader is None:
            raise RuntimeError('cannot import supervisor')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        gpu = module.gpu_admission()
        reservation = safe(f'{OUTPUT}-launch-RESERVED.json')
        if any(safe(f'{OUTPUT}-{name}.json').exists() for name in
               ('launch-RESERVED', 'launch', 'launch-FAILED')):
            raise FileExistsError('launch already attempted')
        attempt = {'phase': phase, 'started': time.time(), 'source': binding,
                   'source_manifest_sha256': MANIFEST_SHA256, 'gpu_admission': gpu,
                   'lock_inode': 26062851, 'attempt': 1}
        write_new(reservation, attempt)
        child = None
        try:
            safe(OUTPUT).mkdir()
            env = {**os.environ, LOCK_ENV: str(lock.fileno()),
                   'CONTEXT_EXTENSION_MANIFEST_SHA256': MANIFEST_SHA256,
                   'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '0,1,2,3'}
            with safe(f'{OUTPUT}/supervisor.log').open('x') as log:
                child = subprocess.Popen([str(ROOT / 'runtime-v2/bin/python'), '-u', str(supervisor)],
                    cwd=safe(SOURCE), env=env, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),))
            result = {**attempt, 'status': 'launched', 'pid': child.pid, 'finished': time.time()}
            write_new(safe(f'{OUTPUT}-launch.json'), result)
            return result
        except Exception as error:
            write_new(safe(f'{OUTPUT}-launch-FAILED.json'), {**attempt,
                'error_type': type(error).__name__, 'pid': child.pid if child else None})
            raise


def build_payload(phase: str) -> dict[str, Any]:
    manifest = HERE / 'deployment-manifest-context-extension-v1.json'
    if not MANIFEST_SHA256 or sha(manifest) != MANIFEST_SHA256:
        raise RuntimeError('reviewed source manifest pin unresolved or changed')
    value = json.loads(manifest.read_bytes())
    if value.get('version') != SOURCE or set(value.get('files', {})) != FILES:
        raise ValueError('wrong manifest inventory')
    for name, digest in value['files'].items():
        if sha(HERE / name) != digest:
            raise ValueError(f'local source changed: {name}')
    payload: dict[str, Any] = {'phase': phase}
    if phase == 'deploy':
        payload.update({'manifest': base64.b64encode(manifest.read_bytes()).decode(),
            'files': {name: base64.b64encode((HERE / name).read_bytes()).decode() for name in FILES}})
    return payload


def render_remote(payload: dict[str, Any]) -> str:
    constants = {'ROOT': str(ROOT), 'SOURCE': SOURCE, 'OUTPUT': OUTPUT,
                 'MACHINE_SHA': MACHINE_SHA, 'MANIFEST_SHA256': MANIFEST_SHA256,
                 'FILES': FILES, 'LOCK_ENV': LOCK_ENV}
    script = ('import base64,fcntl,hashlib,importlib.util,json,os,subprocess,sys,time\n'
              'from pathlib import Path\nfrom typing import Any\n'
              + '\n'.join(f'{name}={value!r}' for name, value in constants.items())
              + '\nROOT=Path(ROOT)\n'
              + '\n'.join(inspect.getsource(function) for function in
                          (sha, write_new, safe, verify_sources, remote_action))
              + '\nprint(json.dumps(remote_action(' + repr(payload) + '),allow_nan=False))\n')
    compile(script, 'context-extension-remote', 'exec')
    return script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('deploy', 'launch'))
    args = parser.parse_args()
    payload = build_payload(args.phase)
    evidence = HERE / 'remote-evidence'
    prefix = f'context-extension-v1-{args.phase}-client'
    reserved = evidence / f'{prefix}-RESERVED.json'
    write_new(reserved, {'phase': args.phase, 'started': time.time(),
                         'manifest_sha256': MANIFEST_SHA256})
    from deploy_expanded_facts_fresh_final_v1 import ssh_transport
    try:
        result = ssh_transport(render_remote(payload), 120)
        write_new(evidence / f'{prefix}-receipt.json', result)
        print(json.dumps(result, indent=2))
    except Exception as error:
        write_new(evidence / f'{prefix}-FAILED.json',
                  {'error_type': type(error).__name__, 'finished': time.time()})
        raise


if __name__ == '__main__':
    main()
