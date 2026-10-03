"""Native-only comparison calibration; never trains or qualifies a KV route."""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any


ROOT = Path('/home/ubuntu/model-mesh-20260926/native-comparison-calibration-v1')
SCHEMA = 'native-comparison-calibration-protocol/v1'
CODE_KEYS = {
    'study_driver', 'launch', 'prepare', 'native_eval', 'base_capture_driver',
    'routing_driver', 'runtime_stages',
}
LIMITS = {
    'minimum_free_bytes': 64 << 30, 'allocator_limit_bytes': 52 << 30,
    'observed_process_ceiling_bytes': 60 << 30, 'disk_free_reserve_bytes': 30 << 30,
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()).hexdigest()


def check(record: dict[str, Any]) -> Path:
    if set(record) != {'path', 'sha256', 'bytes'}:
        raise ValueError('file binding fields changed')
    path = Path(record['path'])
    if (not path.is_absolute() or not path.is_file() or path.is_symlink()
            or path.stat().st_size != record['bytes'] or sha(path) != record['sha256']):
        raise ValueError(f'file binding changed: {path}')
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


def validate(path: Path, review: Path | None = None) -> tuple[dict[str, Any], Any, Any]:
    protocol = json.loads(path.read_text())
    if (set(protocol) != {
            'schema', 'output', 'seed', 'timeout_seconds', 'case_count',
            'direction_count', 'maximum_forwards', 'quality_certified',
            'promotion_allowed', 'training_allowed', 'resource_limits',
            'code', 'inputs', 'base',
        } or protocol.get('schema') != SCHEMA
            or protocol.get('output') != str(ROOT / 'run-v1')
            or protocol.get('seed') != 2026093002
            or protocol.get('timeout_seconds') != 1800
            or protocol.get('case_count') != 72
            or protocol.get('direction_count') != 144
            or protocol.get('maximum_forwards') != 1296
            or protocol.get('quality_certified') is not False
            or protocol.get('promotion_allowed') is not False
            or protocol.get('training_allowed') is not False
            or protocol.get('resource_limits') != LIMITS
            or set(protocol.get('code', {})) != CODE_KEYS
            or set(protocol.get('inputs', {})) != {'calibration', 'plan'}
            or set(protocol.get('base', {})) != {'plan', 'driver', 'review'}):
        raise ValueError('native-only calibration scope changed')
    for group in ('code', 'inputs', 'base'):
        for record in protocol[group].values():
            check(record)
    if check(protocol['code']['study_driver']).resolve() != Path(__file__).resolve():
        raise ValueError('active native driver is not bound')
    prepare = load('native_calibration_prepare', check(protocol['code']['prepare']))
    payload = json.loads(check(protocol['inputs']['calibration']).read_text())
    prepare.validate_payload(payload)
    if review is not None:
        approved = json.loads(review.read_text())
        if (approved.get('verdict') != 'APPROVE_NATIVE_CALIBRATION_EXECUTION'
                or approved.get('protocol_sha256') != sha(path)
                or approved.get('quality_certified') is not False):
            raise ValueError('native calibration review changed')
    return protocol, payload, prepare


def active_plan(protocol: dict[str, Any], base: dict[str, Any], path: Path) -> dict[str, Any]:
    plan = deepcopy(base)
    plan['training_allowed'] = False
    plan['bindings']['native_calibration_protocol'] = {
        'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha(path),
    }
    plan['native_calibration_only'] = True
    plan.pop('plan_sha256', None)
    plan['plan_sha256'] = canonical(plan)
    return plan


def execute(protocol: dict[str, Any], payload: dict[str, Any], prepare: Any,
            plan: dict[str, Any], original: Any, device: Any, output: Path) -> dict[str, Any]:
    device.configure_torch(plan)
    import torch

    torch.set_num_threads(8)
    torch.manual_seed(protocol['seed'])
    core = original.load_frozen_core(plan)
    original.load_bound_helpers(plan)
    evaluation = load('native_calibration_eval', check(protocol['code']['native_eval']))
    runtime = device.build_runtime(plan, core, output, 'recipient')
    if any(parameter.requires_grad for parameter in runtime.model.parameters()):
        raise ValueError('native recipient is not frozen')
    before = device.parameter_manifest(torch, runtime.model)
    geometry = {}
    for case in payload['cases']:
        geometry[case['case_id']] = prepare.validate_rendered_case(
            case['case'], core['mesh_rendering'], runtime.tokenizer
        )
        for counterfactual in (False, True):
            runtime.render(case['case'], counterfactual=counterfactual)
    if len(geometry) != 72 or any(set(value) != {'original', 'counterfactual'}
                                  for value in geometry.values()):
        raise ValueError('render preflight inventory changed')
    preflight = output / 'render-preflight.json'
    write(preflight, geometry)
    preflight_binding = {'path': str(preflight), 'bytes': preflight.stat().st_size,
                         'sha256': sha(preflight)}
    records: list[dict[str, Any]] = []
    with (output / 'measurements.jsonl').open('x') as stream:
        for case in payload['cases']:
            for variant in ('original', 'counterfactual'):
                identity = {
                    'case_id': case['case_id'], 'layout_id': case['layout_id'],
                    'semantic_pair_id': case['semantic_pair_id'], 'variant': variant,
                    'record_count': case['record_count'],
                }
                measured = evaluation.evaluate_direction(
                    torch, runtime, core['mesh_campaign'], case['case'],
                    counterfactual=variant == 'counterfactual',
                    execution_id=f"{case['case_id']}:{variant}",
                )
                if measured.pop('variant', None) != variant:
                    raise ValueError('measurement variant differs from fixed identity')
                if set(measured) & set(identity):
                    raise ValueError('measurement overwrites its fixed identity')
                record = {**identity, **measured}
                if (not isinstance(record['forward_count'], int)
                        or isinstance(record['forward_count'], bool)
                        or not 2 <= record['forward_count'] <= 9):
                    raise ValueError('native forward inventory changed')
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
                stream.flush()
                records.append(record)
                runtime.cleanup_callback()
                device.record_memory(plan, output, 'recipient', 'native_direction_complete',
                                     runtime.device, completed=len(records))
    if len(records) != 144 or sum(row['forward_count'] for row in records) > 1296:
        raise ValueError('native measurement inventory changed')
    after = device.parameter_manifest(torch, runtime.model)
    if after != before:
        raise ValueError('frozen native recipient changed')
    summary = prepare.summarize_rows(payload, records)
    check(preflight_binding)
    result = {
        'schema': 'native-comparison-calibration-result/v1',
        'directions': len(records), 'forward_count': sum(row['forward_count'] for row in records),
        'measurements_sha256': sha(output / 'measurements.jsonl'),
        'render_preflight': {**preflight_binding, 'cases': 72, 'directions': 144},
        'summary': summary, 'recipient_parameter_manifest': before, 'recipient_unchanged': True,
        'adapter_loaded': False, 'source_model_loaded': False, 'training_performed': False,
        'quality_certified': False, 'promotion_allowed': False,
    }
    del runtime, core
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    protocol, payload, prepare = validate(args.protocol, args.review)
    if not args.validate_only and args.review is None:
        parser.error('--review is required for native execution')
    context = load('native_base_context', check(protocol['code']['base_capture_driver']))
    _base, base_plan, original, device = context.context(protocol)
    repair = load('native_exception_cleanup', check(protocol['code']['routing_driver']))
    repair.validate_runtime_stage_binding(protocol, base_plan)
    if args.validate_only:
        print(json.dumps({'protocol_sha256': sha(args.protocol), 'base_validated': True,
                          'torch_imported': 'torch' in sys.modules, 'gpu_started': False}))
        return
    plan = active_plan(protocol, base_plan, args.protocol)
    output = Path(protocol['output'])
    lock = original._acquire_lock(base_plan)
    created = False
    primary_trace = None
    cleanup_error_record = None
    try:
        if shutil.disk_usage(ROOT).free < LIMITS['disk_free_reserve_bytes']:
            raise ValueError('native calibration disk reserve unavailable')
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(exist_ok=False)
        created = True
        write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(),
                                   'protocol_sha256': sha(args.protocol), 'admission': admission})
        write(output / 'runtime-plan.json', plan)
        primary = None
        result = None
        try:
            result = execute(protocol, payload, prepare, plan, original, device, output)
        except BaseException as error:
            primary = error
            primary_trace = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
            repair.clear_exception_frames(error)
            gc.collect()
        try:
            cleanup = device.cleanup(plan, output, 'recipient', final=True)
            if cleanup['allocated_after_cublas_clear'] != 0 or cleanup['reserved_after_cleanup'] != 0:
                raise RuntimeError('native calibration retained CUDA memory')
        except BaseException as cleanup_error:
            cleanup_error_record = {'type': type(cleanup_error).__name__, 'error': str(cleanup_error)}
            if primary is not None:
                raise primary from cleanup_error
            raise
        if primary is not None:
            raise primary
        if result is None:
            raise RuntimeError('native calibration result missing')
        write(output / 'result.json', {**result, 'final_cleanup': cleanup})
        write(output / 'DONE.json', {'pid': os.getpid(), 'unix': time.time(),
                                    'protocol_sha256': sha(args.protocol),
                                    'result_sha256': sha(output / 'result.json'),
                                    'quality_certified': False, 'promotion_allowed': False})
    except BaseException as error:
        if created:
            write(output / 'FAILED.json', {'pid': os.getpid(), 'unix': time.time(),
                                          'type': type(error).__name__, 'error': str(error),
                                          'primary_traceback': primary_trace,
                                          'cleanup_failure': cleanup_error_record,
                                          'protocol_sha256': sha(args.protocol),
                                          'quality_certified': False})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
