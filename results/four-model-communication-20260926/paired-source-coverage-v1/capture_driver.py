"""Fresh coverage TRAIN source captures under the existing GH200 boundary."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

ROOT = Path('/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1')
SCHEMA = 'paired-source-coverage-capture-protocol/v1'
CAPTURE_STORAGE_BUDGET = {
    'free_disk_reserve_bytes': 30 * 1024**3,
    'raw_capture_bytes': 8_977_121_280,
    'serialization_metadata_journal_reserve_bytes': 512 * 1024**2,
    'serialization_metadata_journal_reserve_basis': 'conservative_unmeasured_upper_bound',
    'endpoint_file_reserve_bytes_each': 392 * 1024**2,
    'endpoint_count': 2,
    'atomic_checkpoint_peak_bytes': 392 * 1024**2,
    'phase_peak_bytes': 42_959_372_288,
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record['path'])
    if not path.is_file() or sha(path) != record['sha256']:
        raise ValueError(f'bound input changed: {path}')
    if 'bytes' in record and path.stat().st_size != record['bytes']:
        raise ValueError(f'bound input size changed: {path}')
    return path


def storage_admission(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    budget = protocol.get('capture_storage_budget')
    if not isinstance(budget, dict) or budget != CAPTURE_STORAGE_BUDGET:
        raise ValueError('capture storage budget changed')
    computed = (
        budget['free_disk_reserve_bytes']
        + budget['raw_capture_bytes']
        + budget['serialization_metadata_journal_reserve_bytes']
        + budget['endpoint_count'] * budget['endpoint_file_reserve_bytes_each']
        + budget['atomic_checkpoint_peak_bytes']
    )
    if computed != budget['phase_peak_bytes']:
        raise ValueError('capture storage phase peak is inconsistent')
    probe = output.parent if output.parent.exists() else ROOT
    free = shutil.disk_usage(probe).free
    if free < computed:
        raise RuntimeError(f'insufficient capture-stage disk: free={free} required={computed}')
    return {
        'disk_free_bytes': free,
        'required_free_bytes': computed,
        'budget': budget,
        'serialization_metadata_journal_reserve_measured': False,
    }


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate(path: Path, review: Path | None = None) -> dict[str, Any]:
    p = read(path)
    if (p.get('schema') != SCHEMA or p.get('quality_certified') is not False
            or p.get('training_allowed') is not False or p.get('capture_count') != 58
            or p.get('case_count') != 29 or p.get('output') != str(ROOT / 'capture-v1')
            or p.get('timeout_seconds') != 1800
            or p.get('raw_content_bytes') != 8_977_121_280
            or p.get('capture_storage_budget') != CAPTURE_STORAGE_BUDGET):
        raise ValueError('capture scope changed')
    if set(p.get('code', {})) != {'capture_driver', 'pair_prepare', 'pair_capture', 'launch'}:
        raise ValueError('capture code closure changed')
    for group in ('code', 'inputs', 'base', 'prepared_bindings'):
        for record in p[group].values():
            check(record)
    prepared = read(Path(p['inputs']['prepared']['path']))
    selection = read(Path(p['inputs']['selection']['path']))
    schedules = read(Path(p['inputs']['schedules']['path']))
    if (prepared.get('schema') != 'paired-source-coverage-prepared/v1'
            or prepared.get('prepared_sha256') != canonical_sha(
                {key: value for key, value in prepared.items() if key != 'prepared_sha256'})):
        raise ValueError('prepared coverage artifact changed')
    selection_body = {key: value for key, value in selection.items() if key != 'selection_sha256'}
    schedules_body = {key: value for key, value in schedules.items() if key != 'schedules_sha256'}
    if (selection.get('selection_sha256') != canonical_sha(selection_body)
            or schedules.get('schedules_sha256') != canonical_sha(schedules_body)
            or any(selection.get(key) != prepared['selection'][key]
                   for key in prepared['selection'])
            or any(schedules.get(key) != prepared['schedules'][key]
                   for key in prepared['schedules'])):
        raise ValueError('standalone selection or schedules differ from prepared artifact')
    if set(prepared['bindings']) != set(p['prepared_bindings']):
        raise ValueError('prepared dependency closure changed')
    for name, expected in prepared['bindings'].items():
        actual = p['prepared_bindings'][name]
        if any(actual[key] != expected[key] for key in ('bytes', 'sha256')):
            raise ValueError(f'prepared dependency differs: {name}')
    for name in ('pair_prepare', 'pair_capture'):
        if p['prepared_bindings'][name] != p['code'][name]:
            raise ValueError(f'executed code differs from preparation: {name}')
    if Path(p['code']['capture_driver']['path']).resolve() != Path(__file__).resolve():
        raise ValueError('active driver is not bound')
    if p['base']['plan']['sha256'] != '094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda':
        raise ValueError('CUDA base plan changed')
    if review is not None:
        r = read(review)
        if (r.get('verdict') != 'APPROVE_CAPTURE_EXECUTION'
                or r.get('protocol_sha256') != sha(path)
                or r.get('quality_certified') is not False):
            raise ValueError('review differs from capture protocol')
    return p


def context(p: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    base = load('paired_base_driver', check(p['base']['driver']))
    _api, plan, _review, original, device = base._validated_context(
        check(p['base']['plan']), check(p['base']['review']))
    return base, plan, original, device


def capture(p: dict[str, Any], plan: Any, original: Any, device: Any, output: Path) -> dict[str, Any]:
    # Environment and admission precede imports which can initialize a GPU.
    controls = device.configure_torch(plan)
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(20260926)
    core = original.load_frozen_core(plan)
    original.load_bound_helpers(plan)
    stages = load('runtime_stages', check(plan['bindings']['runtime_stages.py']))
    prepare = load('pair_prepare', check(p['code']['pair_prepare']))
    capture_api = load('pair_capture', check(p['code']['pair_capture']))
    prepared = prepare.validate_prepared(check(p['inputs']['prepared']),
        binding_overrides={name: Path(record['path']) for name, record in p['prepared_bindings'].items()})
    runtime = device.build_runtime(plan, core, output, 'source')
    target_tokenizer = core['mesh_campaign'].AutoTokenizer.from_pretrained(
        device._validate_runtime_views(plan)[1]['models']['phi3']['path'],
        use_fast=True, trust_remote_code=False, local_files_only=True)
    execution = {
        'plan_sha256': p['protocol_sha256'], 'base_plan_sha256': plan['plan_sha256'],
        'device': 'cuda:0', 'source_dtype': 'float16', 'attention': 'eager',
        'source_process_id': os.getpid(), 'source_identity': runtime.identity,
        'model_artifacts_sha256': runtime.model_artifacts_sha256,
    }
    result = capture_api.capture_pairs(
        prepared=prepared, output=output / 'source', runtime=runtime,
        target_tokenizer=target_tokenizer, campaign=core['mesh_campaign'],
        renderer=core['mesh_rendering'], capture_one=stages._capture_source,
        execution=execution)
    if (result.get('capture_count') != 58 or result.get('case_count') != 29
            or result.get('raw_content_bytes') != 8_977_121_280):
        raise ValueError('capture result inventory incomplete')
    manifest = output / 'source/capture-manifest.json'
    del runtime, target_tokenizer
    gc.collect()
    cleanup = device.cleanup(plan, output, 'source', final=True)
    return {'capture_count': 58, 'case_count': 29,
            'raw_content_bytes': 8_977_121_280,
            'manifest': {'path': str(manifest), 'bytes': manifest.stat().st_size,
                         'sha256': sha(manifest)},
            'precision_controls': controls, 'final_cleanup': cleanup,
            'quality_certified': False, 'training_performed': False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    p = validate(args.protocol, args.review)
    output = Path(p['output'])
    storage_preflight = None
    if not args.validate_only:
        # This check intentionally precedes even the validated runtime context import.
        storage_preflight = storage_admission(p, output)
    _base, plan, original, device = context(p)
    if args.validate_only:
        print(json.dumps({'protocol_sha256': sha(args.protocol), 'base_validated': True,
                          'torch_imported': 'torch' in sys.modules, 'gpu_started': False}))
        return
    if args.review is None:
        parser.error('--review required for execution')
    p['protocol_sha256'] = sha(args.protocol)
    lock = original._acquire_lock(plan)
    created = False
    try:
        storage = storage_admission(p, output)
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(),
              'protocol_sha256': p['protocol_sha256'], 'admission': admission,
              'capture_storage_preflight': storage_preflight,
              'capture_storage_admission': storage})
        result = capture(p, plan, original, device, output)
        write(output / 'result.json', result)
        write(output / 'DONE.json', {'pid': os.getpid(), 'unix': time.time(),
              'protocol_sha256': p['protocol_sha256'], 'result_sha256': sha(output / 'result.json'),
              'quality_certified': False})
    except BaseException as error:
        if created:
            write(output / 'FAILED.json', {'pid': os.getpid(), 'unix': time.time(),
                  'error': str(error), 'type': type(error).__name__})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
