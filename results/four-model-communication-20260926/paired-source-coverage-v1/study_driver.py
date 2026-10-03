"""One matched training arm with exact input bindings and inherited GPU limits."""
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


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def file_sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def check(record: dict) -> Path:
    path = Path(record['path'])
    if file_sha(path) != record['sha256'] or path.stat().st_size != record['bytes']:
        raise ValueError(f'changed input: {path}')
    return path


def dead(pid: int) -> None:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid < 2:
        raise ValueError('invalid owned process identity')
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise ValueError('source process is still active')


def validate(path: Path, review_path: Path | None = None) -> dict:
    p = json.loads(path.read_text())
    if (p.get('schema') != 'paired-source-coverage-training-protocol/v1'
            or p.get('arm') not in ('broad', 'repetition')
            or p.get('updates') != 116 or p.get('timeout_seconds') != 1800
            or p.get('quality_certified') is not False or p.get('promotion_allowed') is not False):
        raise ValueError('training scope changed')
    expected = '/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1/train-' + p['arm'] + '-v1'
    if p.get('output') != expected:
        raise ValueError('training destination changed')
    if (p.get('inputs', {}).get('study_plan', {}).get('sha256')
            != 'd2c761d5893256c4af0de96ca436fcd7301164e2fa62c4990626e1014552c854'
            or p.get('inputs', {}).get('decision_contract', {}).get('sha256')
            != '01ef301c799c1ce9ea4fb712a448e6df274fe03106fea578a3c45670b05d3ba6'):
        raise ValueError('prospective plan or decision contract changed')
    for group in ('code', 'inputs', 'base'):
        for record in p[group].values():
            check(record)
    if Path(p['code']['study_driver']['path']).resolve() != Path(__file__).resolve():
        raise ValueError('active training driver is not bound')
    done = json.loads(check(p['inputs']['capture_done']).read_text())
    exited = json.loads(check(p['inputs']['capture_exit']).read_text())
    release = json.loads(check(p['inputs']['capture_release']).read_text())
    result = json.loads(check(p['inputs']['capture_result']).read_text())
    capture_protocol = json.loads(check(p['inputs']['capture_protocol']).read_text())
    if (done['pid'] != exited['pid'] or exited['returncode'] != 0 or exited['driver_running']
            or done['result_sha256'] != p['inputs']['capture_result']['sha256']
            or result['manifest'] != p['inputs']['capture_manifest']
            or done['protocol_sha256'] != p['inputs']['capture_protocol']['sha256']
            or exited['protocol_sha256'] != done['protocol_sha256']
            or release.get('gpu_lane_released') is not True
            or release.get('source_pid') != done['pid']
            or release.get('protocol_sha256') != done['protocol_sha256']
            or capture_protocol['inputs']['prepared'] != p['inputs']['prepared']):
        raise ValueError('source completion and release links changed')
    dead(done['pid'])
    if p['inputs']['parent_checkpoint']['sha256'] != '222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137':
        raise ValueError('common parent changed')
    if review_path is not None:
        review = json.loads(review_path.read_text())
        if (review.get('verdict') != 'APPROVE_TRAINING_EXECUTION'
                or review.get('protocol_sha256') != file_sha(path)
                or review.get('quality_certified') is not False):
            raise ValueError('training review differs from protocol')
    return p


def execute(p: dict, plan: dict, original: Any, device: Any, boundary: Any, output: Path) -> dict:
    device.configure_torch(plan)
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(20260929)
    core = original.load_frozen_core(plan)
    original.load_bound_helpers(plan)
    load('runtime_stages', Path(plan['bindings']['runtime_stages.py']['path']))
    for name in ('pair_prepare', 'pair_capture', 'pair_train', 'pair_training_stage'):
        load(name, check(p['code'][name]))
    core.update({name: sys.modules[name] for name in ('pair_train', 'pair_capture', 'runtime_cache')})
    pilot = load('pair_pilot_runtime', check(p['code']['pilot_runtime']))
    prepare = sys.modules['pair_prepare']
    prepared = prepare.validate_prepared(check(p['inputs']['prepared']), verify_bindings=False)
    runtime_plan = json.loads(json.dumps(plan))
    runtime_plan['bindings']['checkpoint'] = p['inputs']['parent_checkpoint']
    runtime_plan['bindings']['protocol'] = p['protocol_binding']
    runtime_plan['training_allowed'] = True
    runtime_plan['paired_source_training'] = {'arm': p['arm'], 'updates': 116,
        'protocol_sha256': p['protocol_sha256'], 'prepared_sha256': prepared['prepared_sha256']}
    runtime_plan.pop('plan_sha256')
    runtime_plan['plan_sha256'] = hashlib.sha256(json.dumps(runtime_plan,
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    boundary.write(output / 'runtime-plan.json', runtime_plan)
    result = sys.modules['pair_training_stage'].run_training_stage(
        output, runtime_plan, core, device, pilot, prepared,
        check(p['inputs']['capture_manifest']), check(p['inputs']['parent_checkpoint']), p['arm'])
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    p = validate(args.protocol, args.review)
    boundary = load('paired_capture_boundary', check(p['code']['capture_driver']))
    _base, plan, original, device = boundary.context(p)
    if args.validate_only:
        print(json.dumps({'protocol_sha256': file_sha(args.protocol), 'gpu_started': False,
                          'torch_imported': 'torch' in sys.modules, 'arm': p['arm']}))
        return
    if args.review is None:
        parser.error('--review required for execution')
    p['protocol_sha256'] = file_sha(args.protocol)
    p['protocol_binding'] = {'path': str(args.protocol.resolve()),
        'bytes': args.protocol.stat().st_size, 'sha256': p['protocol_sha256']}
    output = Path(p['output'])
    lock = original._acquire_lock(plan)
    created = False
    try:
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        boundary.write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(),
            'protocol_sha256': p['protocol_sha256'], 'arm': p['arm'], 'admission': admission})
        result = execute(p, plan, original, device, boundary, output)
        boundary.write(output / 'result.json', result)
        boundary.write(output / 'DONE.json', {'pid': os.getpid(), 'unix': time.time(),
            'result_sha256': file_sha(output / 'result.json'), 'protocol_sha256': p['protocol_sha256'],
            'quality_certified': False, 'promotion_allowed': False})
    except BaseException as error:
        if created:
            boundary.write(output / 'FAILED.json', {'pid': os.getpid(), 'unix': time.time(),
                'error_type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
