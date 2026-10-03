"""Bounded two-host native screening, with a cross-host parity barrier."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any


ROOT = Path('/home/ubuntu/model-mesh-20260926/native-roster-preflight-v1/attempt-v2')
SCHEMA = 'four-model-native-roster-runtime/v1'
WORKERS = {
    'gh200': {'aliases': ['qwen3', 'phi3'], 'protected_pid': 25085,
              'uuid': 'GPU-6921986c-762e-7cca-b03f-abc354e13109'},
    'h100': {'aliases': ['granite', 'olmo2'], 'protected_pid': 68068,
             'uuid': 'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e'},
}
CODE_KEYS = {'roster_runtime', 'native_eval', 'mesh_rendering', 'prepare', 'driver', 'launch'}
VERSIONS = {'torch': '2.7.0', 'transformers': '4.57.3', 'tokenizers': '0.22.2',
            'jinja2': '3.1.6', 'MarkupSafe': '2.0.1'}
LIMITS = {'minimum_free_bytes': 50 << 30, 'allocator_limit_bytes': 44 << 30,
          'process_ceiling_bytes': 48 << 30, 'disk_reserve_bytes': 30 << 30,
          'minimum_host_available_bytes': 64 << 30, 'process_rss_ceiling_bytes': 64 << 30}
PARITY_CHECKS = {
    'complete_inventory', 'identical_gold_ids', 'identical_render_input_ids',
    'identical_primary_and_accepted_eos', 'identical_generated_ids', 'identical_termination',
    'identical_teacher_argmax', 'maximum_abs_nll_delta', 'identical_parameter_manifest',
    'frozen_model_lineage',
}


def sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def check(record: dict[str, Any]) -> Path:
    if set(record) != {'path', 'bytes', 'sha256'}:
        raise ValueError('file binding fields changed')
    path = Path(record['path'])
    if (not path.is_absolute() or not path.is_file() or path.is_symlink()
            or path.stat().st_size != record['bytes'] or sha(path) != record['sha256']):
        raise ValueError(f'bound file changed: {path}')
    return path


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def validate(path: Path, review: Path | None = None) -> tuple[dict[str, Any], Any]:
    protocol = json.loads(path.read_text())
    worker = WORKERS.get(protocol.get('worker_id'))
    if (worker is None or protocol.get('schema') != SCHEMA
            or protocol.get('models') != ['granite', 'olmo2', 'phi3', 'qwen3']
            or protocol.get('assigned_aliases') != worker['aliases']
            or protocol.get('seed') != 2026093003
            or protocol.get('checkpoint_load_dtype') != 'float16'
            or protocol.get('execution_dtype') != 'float32'
            or protocol.get('attention') != 'eager'
            or protocol.get('maximum_prefix_tokens') != 1536
            or protocol.get('maximum_total_tokens') != 2048
            or protocol.get('quality_certified') is not False
            or protocol.get('promotion_allowed') is not False
            or protocol.get('training_authorized') is not False
            or protocol.get('runtime_versions') != VERSIONS
            or protocol.get('output_root') != str(ROOT / protocol['worker_id'])
            or protocol.get('timeout_seconds') != {'parity': 600, 'evaluation': 1800}
            or protocol.get('cuda') != {'device': 'cuda:0', 'gpu_uuid': worker['uuid'],
                                       'protected_pid': worker['protected_pid'], **LIMITS}
            or protocol.get('phases') != {
                'parity': {'aliases': ['phi3'], 'cases': 4, 'directions': 8, 'maximum_forwards': 72},
                'evaluation': {'aliases': ['granite', 'olmo2', 'phi3', 'qwen3'],
                               'cases': 64, 'directions': 128, 'maximum_forwards': 1152},
            }
            or protocol.get('parity_gate') != {'maximum_abs_nll_delta': 0.001,
                                              'exact_generated_ids': True,
                                              'exact_termination': True,
                                              'exact_teacher_argmax': True}
            or set(protocol.get('code', {})) != CODE_KEYS):
        raise ValueError('frozen native study contract changed')
    lock = protocol.get('lock', {})
    if (set(lock) != {'path', 'device', 'inode'}
            or lock['path'] != '/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock'
            or not isinstance(lock['device'], int) or not isinstance(lock['inode'], int)):
        raise ValueError('persistent task lock binding changed')
    for record in [*protocol['code'].values(), protocol['manifest'], protocol['data'],
                   protocol['plan'], protocol['parity_comparator']]:
        check(record)
    if check(protocol['code']['driver']).resolve() != Path(__file__).resolve():
        raise ValueError('unbound active driver')
    prepare = load('native_roster_prepare', check(protocol['code']['prepare']))
    payload = json.loads(check(protocol['data']).read_text())
    prepare.validate_payload(payload)
    actual_versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if actual_versions != VERSIONS:
        raise ValueError(f'native inference package versions differ: {actual_versions}')
    if review is not None:
        approval = json.loads(review.read_text())
        if (approval.get('verdict') != 'APPROVE_NATIVE_ROSTER_PREFLIGHT'
                or sha(path) not in approval.get('protocol_sha256s', [])
                or approval.get('quality_certified') is not False):
            raise ValueError('native roster review is not bound')
    return protocol, payload


def host_memory() -> dict[str, int]:
    def read(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == key + ':':
                if len(parts) != 3 or parts[2] != 'kB':
                    raise ValueError('unrecognized host memory units')
                return int(parts[1]) * 1024
        raise ValueError('host memory evidence unavailable')
    return {'available_bytes': read('/proc/meminfo', 'MemAvailable'),
            'process_rss_bytes': read('/proc/self/status', 'VmRSS')}


def resources(protocol: dict[str, Any], *, admission: bool) -> dict[str, Any]:
    limits = protocol['cuda']
    host = host_memory()
    if admission and host['available_bytes'] < limits['minimum_host_available_bytes']:
        raise ValueError('host memory admission reserve unavailable')
    if host['process_rss_bytes'] > limits['process_rss_ceiling_bytes']:
        raise ValueError('host process RSS ceiling exceeded')
    lines = subprocess.check_output([
        'nvidia-smi', '--query-gpu=uuid,memory.free,memory.total',
        '--format=csv,noheader,nounits',
    ], text=True)
    gpu = None
    for row in csv.reader(lines.splitlines(), skipinitialspace=True):
        if row[0] == limits['gpu_uuid']:
            gpu = {'uuid': row[0], 'free_bytes': int(row[1]) << 20,
                   'total_bytes': int(row[2]) << 20}
    if gpu is None or (admission and gpu['free_bytes'] < limits['minimum_free_bytes']):
        raise ValueError('GPU admission free-memory gate failed')
    apps = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
        '--format=csv,noheader,nounits',
    ], text=True)
    own_bytes = 0
    observed = []
    for row in csv.reader(apps.splitlines(), skipinitialspace=True):
        if not row or row[0] != limits['gpu_uuid']:
            continue
        pid, used = int(row[1]), int(row[2]) << 20
        if pid not in {limits['protected_pid'], os.getpid()}:
            raise ValueError(f'unexpected GPU job shares research device: {pid}')
        if pid == os.getpid():
            own_bytes = used
        observed.append({'pid': pid, 'used_bytes': used})
    if own_bytes > limits['process_ceiling_bytes']:
        raise ValueError('native process exceeded its memory ceiling')
    free_disk = shutil.disk_usage(ROOT).free
    if free_disk < limits['disk_reserve_bytes']:
        raise ValueError('native study disk reserve unavailable')
    return {'gpu': gpu, 'host_memory': host, 'processes': observed, 'own_bytes': own_bytes,
            'free_disk_bytes': free_disk, 'unix': time.time()}


def verify_parity(protocol: dict[str, Any], protocol_path: Path, gate_path: Path,
                  review_path: Path) -> dict[str, Any]:
    gate = json.loads(gate_path.read_text())
    review = json.loads(review_path.read_text())
    checks = gate.get('checks', {})
    if (gate.get('schema') != 'native-roster-cross-host-parity/v1'
            or gate.get('passed') is not True or gate.get('quality_certified') is not False
            or gate.get('promotion_allowed') is not False or gate.get('training_performed') is not False
            or gate.get('protocol_sha256s') != review.get('protocol_sha256s')
            or len(set(gate.get('protocol_sha256s', []))) != 2
            or sha(protocol_path) not in gate.get('protocol_sha256s', [])
            or gate.get('data_sha256') != protocol['data']['sha256']
            or gate.get('manifest_sha256') != protocol['manifest']['sha256']
            or gate.get('comparator_sha256') != protocol['parity_comparator']['sha256']
            or set(checks) != PARITY_CHECKS or any(value is not True for value in checks.values())
            or gate.get('failed_checks') != []
            or gate.get('details', {}).get('all_checks_passed') is not True
            or gate.get('criteria') != protocol['parity_gate']
            or set(gate.get('hosts', {})) != set(WORKERS)):
        raise ValueError('cross-host parity gate failed')
    hosts = list(gate['hosts'].values())
    if (any(host.get('returncode') != 0 or host.get('strict_zero_cleanup') is not True
            or host.get('directions') != 8 for host in hosts)
            or not hosts[0].get('model_identity')
            or hosts[0]['model_identity'] != hosts[1].get('model_identity')
            or not hosts[0].get('parameter_manifest_sha256')
            or hosts[0]['parameter_manifest_sha256'] != hosts[1].get('parameter_manifest_sha256')):
        raise ValueError('cross-host parity lineage or lifecycle failed')
    local = gate['hosts'][protocol['worker_id']]
    phase = Path(protocol['output_root']) / 'parity-v1'
    if (local.get('result_sha256') != sha(phase / 'result.json')
            or local.get('measurements_sha256') != sha(phase / 'phi3/measurements.jsonl')
            or local.get('returncode') != 0):
        raise ValueError('local parity evidence differs from gate')
    return gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--phase', choices=['parity', 'evaluation'], default='parity')
    parser.add_argument('--parity-gate', type=Path)
    parser.add_argument('--parity-gate-sha256')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.review)
    if args.validate_only:
        print(json.dumps({'protocol_sha256': sha(args.protocol), 'cpu_validation_passed': True,
                          'torch_imported': 'torch' in sys.modules, 'gpu_started': False}))
        return
    if args.review is None:
        parser.error('--review is required for execution')
    parity = None
    if args.phase == 'evaluation':
        if args.parity_gate is None:
            parser.error('evaluation requires --parity-gate')
        if sha(args.parity_gate) != args.parity_gate_sha256:
            raise ValueError('cross-host parity receipt hash differs')
        parity = verify_parity(protocol, args.protocol, args.parity_gate, args.review)
    lock = Path(protocol['lock']['path']).open('r+')
    lock_stat = os.fstat(lock.fileno())
    if (lock_stat.st_dev, lock_stat.st_ino) != (protocol['lock']['device'], protocol['lock']['inode']):
        lock.close()
        raise ValueError('persistent lock was replaced')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol['output_root']) / f'{args.phase}-v1'
    created = False
    try:
        admission = resources(protocol, admission=True)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(), 'phase': args.phase,
                                   'protocol_sha256': sha(args.protocol), 'admission': admission})
        os.environ.update({'CUDA_VISIBLE_DEVICES': protocol['cuda']['gpu_uuid'],
                           'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'USE_TF': '0', 'USE_FLAX': '0',
                           'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
        import torch

        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(protocol['cuda']['allocator_limit_bytes'] / total, 0)
        write(output / 'runtime-controls.json', {
            'torch': torch.__version__,
            'cuda': getattr(getattr(torch, 'version', None), 'cuda', None),
            'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'allocator_limit_bytes': protocol['cuda']['allocator_limit_bytes'],
            'device_total_memory': total,
        })
        api = load('roster_runtime', check(protocol['code']['roster_runtime']))
        aliases = ['phi3'] if args.phase == 'parity' else protocol['assigned_aliases']
        completed = {}
        with (output / 'resource-observations.jsonl').open('x') as stream:
            def monitor(progress: dict[str, Any]) -> None:
                row = {'progress': progress, 'resources': resources(protocol, admission=False)}
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
                stream.flush()

            for alias in aliases:
                resources(protocol, admission=True)
                destination = output / alias
                destination.mkdir()
                model_result = api.evaluate_model(protocol, payload, alias, args.phase,
                                                  destination, monitor=monitor)
                if model_result.get('quality_certified') is not False:
                    raise ValueError('native result cannot certify a route')
                write(destination / 'result.json', model_result)
                completed[alias] = binding(destination / 'result.json')
        result = {'schema': 'native-roster-worker-result/v1', 'phase': args.phase,
                  'worker_id': protocol['worker_id'], 'protocol_sha256': sha(args.protocol),
                  'models': completed, 'quality_certified': False, 'promotion_allowed': False,
                  'training_performed': False, 'parity_gate': parity,
                  'resources_final': resources(protocol, admission=False)}
        write(output / 'result.json', result)
        write(output / 'DONE.json', {'unix': time.time(), 'pid': os.getpid(),
                                    'result_sha256': sha(output / 'result.json'),
                                    'quality_certified': False})
    except BaseException as error:
        if created:
            write(output / 'FAILED.json', {'unix': time.time(), 'pid': os.getpid(),
                                          'error': str(error), 'type': type(error).__name__,
                                          'traceback': traceback.format_exc(),
                                          'quality_certified': False})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
