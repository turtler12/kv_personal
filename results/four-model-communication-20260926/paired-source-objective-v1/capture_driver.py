"""Fresh, paired TRAIN source captures under the existing GH200 boundary."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path('/home/ubuntu/model-mesh-20260926/paired-source-objective-v1')
SCHEMA = 'paired-source-capture-protocol/v1'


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


def check(record: dict[str, Any]) -> Path:
    path = Path(record['path'])
    if not path.is_file() or sha(path) != record['sha256']:
        raise ValueError(f'bound input changed: {path}')
    if 'bytes' in record and path.stat().st_size != record['bytes']:
        raise ValueError(f'bound input size changed: {path}')
    return path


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
            or p.get('training_allowed') is not False or p.get('capture_count') != 32
            or p.get('case_count') != 16 or p.get('output') != str(ROOT / 'capture-v1')
            or p.get('timeout_seconds') != 1200):
        raise ValueError('capture scope changed')
    if set(p.get('code', {})) != {'capture_driver', 'pair_prepare', 'pair_capture', 'launch'}:
        raise ValueError('capture code closure changed')
    for group in ('code', 'inputs', 'base', 'prepared_bindings'):
        for record in p[group].values():
            check(record)
    prepared = read(Path(p['inputs']['prepared']['path']))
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
    if result.get('capture_count') != 32 or result.get('case_count') != 16:
        raise ValueError('capture result inventory incomplete')
    manifest = output / 'source/capture-manifest.json'
    del runtime, target_tokenizer
    gc.collect()
    cleanup = device.cleanup(plan, output, 'source', final=True)
    return {'capture_count': 32, 'case_count': 16,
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
    _base, plan, original, device = context(p)
    if args.validate_only:
        print(json.dumps({'protocol_sha256': sha(args.protocol), 'base_validated': True,
                          'torch_imported': 'torch' in sys.modules, 'gpu_started': False}))
        return
    if args.review is None:
        parser.error('--review required for execution')
    p['protocol_sha256'] = sha(args.protocol)
    output = Path(p['output'])
    lock = original._acquire_lock(plan)
    created = False
    try:
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(),
              'protocol_sha256': p['protocol_sha256'], 'admission': admission})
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
