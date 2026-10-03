"""Controlled 2048-unique-document adapter pilot with new validation."""
from __future__ import annotations

import argparse
import fcntl
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any

SCHEMA = 'natural-scale-pilot-protocol/v1'
PARENT_SHA = '222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137'
CODE_FILES = {'driver': 'pilot_driver.py', 'launch': 'transfer_launch.py', 'base_driver': 'base_driver.py',
              'runtime': 'transfer_runtime.py', 'scoring': 'continuation_scoring.py',
              'controls': 'transfer_controls.py', 'prepare': 'prepare_data.py', 'training': 'train_core.py',
              'roster_runtime': 'roster_runtime.py', 'resource_guard': 'resource_guard.py',
              'mesh_adapter': 'mesh_adapter.py', 'mesh_architectures': 'mesh_architectures.py',
              'mesh_rendering': 'mesh_rendering.py'}


def sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record['path'])
    if (set(record) != {'path', 'bytes', 'sha256'} or not path.is_absolute()
            or not path.is_file() or path.is_symlink() or path.stat().st_size != record['bytes']
            or sha(path) != record['sha256']):
        raise ValueError(f'file binding changed: {path}')
    return path


def validate(path: Path, expected: str) -> tuple[Any, Any]:
    if sha(path) != expected:
        raise ValueError('protocol changed')
    p = json.loads(path.read_text())
    if (p.get('schema') != SCHEMA or p.get('worker_id') != 'gh200'
            or p.get('seed') != 2026100101 or p.get('updates') != 2048
            or p.get('train_cases') != 2048 or p.get('validation_cases') != 64
            or p.get('case_count') != 2112 or p.get('scored_tokens') != 64
            or p.get('timeout_seconds') != 3600
            or p.get('stage_timeout_seconds') != {'source': 1200, 'recipient': 2400}
            or p.get('optimizer') != {'name': 'AdamW', 'lr': 1e-5, 'eps': 1e-6,
                                     'weight_decay': 0.01, 'foreach': False, 'clip_norm': 1.0}
            or p.get('objective') != {'ce': 1.0, 'kl_native_to_mapped': 1.0,
                                     'normalized_prefix_cache_mse': 0.02}
            or p.get('checkpoint_steps') != [0, 1024, 2048] or p.get('sole_evaluation_step') != 2048
            or p.get('comparison_baselines') != ['parent', 'reference']
            or p.get('first_block_parity') != {'rows': 512, 'atol': 1e-5}
            or p.get('validation_gates_per_bucket') != {
                'minimum_mean_nll_gap_improvement': 0.1,
                'minimum_mean_teacher_kl_improvement': 0.1,
                'minimum_joint_improved_cases': 20,
                'source_control_mean_nll_and_kl_strict_advantage': True,
                'minimum_cases_beating_all_controls': 20}
            or p.get('absolute_diagnostic_gates_per_bucket') != {
                'maximum_nll_gap': 0.02, 'maximum_teacher_kl': 0.02}
            or p.get('parity') != {'exact_argmax': True, 'nll_tolerance': 1e-4, 'kl_tolerance': 1e-5}
            or p.get('training_authorized') is not True
            or p.get('quality_certified') is not False or p.get('promotion_allowed') is not False
            or p.get('checkpoint', {}).get('sha256') != PARENT_SHA
            or p.get('checkpoint', {}).get('bytes') != 392225205
            or p.get('reference_checkpoint', {}).get('sha256') != '2f64d70bbe3990942c641c669ba2761b339ca80fef1f54709b5db4a070c91c1c'
            or p.get('reference_checkpoint', {}).get('bytes') != 392225017
            or set(p.get('code', {})) != set(CODE_FILES)):
        raise ValueError('prospective pilot contract changed')
    for key, name in CODE_FILES.items():
        if check(p['code'][key]).resolve() != Path(__file__).resolve().parent / name:
            raise ValueError('dependency differs from bound sibling')
    for record in [p['manifest'], p['data'], p['plan'], p['checkpoint'], p['reference_checkpoint'], p['first_block_reference']]:
        check(record)
    import resource_guard as guard
    import prepare_data
    if (p['cuda'] != {'device': 'cuda:0', 'gpu_uuid': 'GPU-6921986c-762e-7cca-b03f-abc354e13109',
                      'protected_pid': 25085, **guard.LIMITS}
            or p['runtime_versions'] != guard.VERSIONS
            or {k: importlib.metadata.version(k) for k in guard.VERSIONS} != guard.VERSIONS):
        raise ValueError('CUDA or package contract changed')
    payload = json.loads(check(p['data']).read_text())
    prepare_data.validate_payload(payload)
    return p, payload


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def save_checkpoint(adapter: Any, step: int, protocol: Any, output: Path, torch: Any,
                    parent_record: Any) -> dict[str, Any]:
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH
    import resource_guard as guard
    state = {name: value.detach().cpu().clone() for name, value in adapter.state_dict().items()}
    saved = {'schema': 'mesh-directed-adapter/v2', 'step': step, 'pilot_update': step,
        'parent_step': 4608, 'dimensions': adapter.dimensions, 'state_dict': state,
        'position_feature_schema': POSITION_FEATURE_SCHEMA, 'position_feature_width': POSITION_FEATURE_WIDTH,
        'provenance': dict(parent_record['provenance']), 'parent_checkpoint_sha256': PARENT_SHA,
        'training_data_sha256': protocol['data']['sha256'], 'target_supervision': 'online',
        'target_supervision_transition': {'from': parent_record.get('target_supervision', 'capture'),
                                        'to': 'online', 'parent_checkpoint_sha256': PARENT_SHA},
        'quality_certified': False, 'promotion_allowed': False}
    path = output / f'step-{step:05d}.pt'
    with path.open('xb') as stream:
        torch.save(saved, stream)
        stream.flush()
        os.fsync(stream.fileno())
    record = guard.binding(path)
    write(output / f'step-{step:05d}.json', record)
    return record


def load_endpoint(record: Any, torch: Any, expected_step: int) -> Any:
    from mesh_adapter import PositionAwareAdapter
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH
    saved = torch.load(check(record), weights_only=True, map_location='cpu')
    if (saved.get('schema') != 'mesh-directed-adapter/v2' or saved.get('pilot_update') != expected_step
            or saved.get('step') != expected_step or saved.get('parent_checkpoint_sha256') != PARENT_SHA
            or saved.get('quality_certified') is not False or saved.get('promotion_allowed') is not False
            or saved.get('position_feature_schema') != POSITION_FEATURE_SCHEMA
            or saved.get('position_feature_width') != POSITION_FEATURE_WIDTH):
        raise ValueError('endpoint reload lineage changed')
    adapter = PositionAwareAdapter(**saved['dimensions']).to('cuda:0')
    adapter.load_state_dict(saved['state_dict'], strict=True)
    return adapter.eval().requires_grad_(False)


def train(runtime: Any, protocol: Any, payload: Any, manifest: Any, captures: Any,
          output: Path, torch: Any, monitor: Any) -> dict[str, Any]:
    import base_driver as base
    import train_core
    import mesh_rendering as rendering
    import roster_runtime as roster
    out = output / 'training'
    out.mkdir()
    index = {case['id']: case for case in payload['cases']}
    adapter = base.load_adapter(protocol, manifest, torch)
    adapter.train().requires_grad_(True)
    parent_record = torch.load(check(protocol['checkpoint']), weights_only=True, map_location='cpu')
    del parent_record['state_dict']
    before = roster.parameter_manifest(torch, adapter)
    write(out / 'adapter-before.json', before)
    checkpoints = {'0': save_checkpoint(adapter, 0, protocol, out, torch, parent_record)}
    optimizer = train_core.build_optimizer(adapter, torch)
    reference = [json.loads(line) for line in check(protocol['first_block_reference']).read_text().splitlines()][:512]
    if len(reference) != 512:
        raise ValueError('first block reference inventory changed')
    first_block_maximum_delta = 0.0
    rows = out / 'updates.jsonl'
    with rows.open('x') as stream:
        def load_step(record: Any) -> tuple[Any, Any, Any]:
            case = index[record['case_id']]
            if case['id'] not in payload['training_ids']:
                raise ValueError('validation entered optimization')
            source_record = captures[case['id']]
            saved = torch.load(check(source_record['file']), weights_only=True, map_location='cpu')
            if saved['case_id'] != case['id'] or saved['article_sha256'] != case['article_sha256']:
                raise ValueError('source identity changed')
            rendered = base.checked_render(runtime, case, rendering)
            source = saved['source'].to('cuda:0').detach()
            plan = rendering.alignment_plan(saved['source_geometry'], rendered['geometry'], device='cuda:0')
            return source, plan, rendered

        def row_sink(row: Any) -> None:
            nonlocal first_block_maximum_delta
            step = row['step']
            if step <= 512:
                previous = reference[step - 1]
                if previous['step'] != step or previous['case_id'] != row['case_id']:
                    raise ValueError('first block reference order changed')
                delta = max(abs(row[key] - previous[key]) for key in
                            ('ce', 'kl_native_to_mapped', 'normalized_prefix_cache_mse', 'loss'))
                first_block_maximum_delta = max(first_block_maximum_delta, delta)
                if delta > 1e-5:
                    raise ValueError(f'first block numerical parity failed at step {step}: {delta}')
            row['source_file'] = captures[row['case_id']]['file']
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()
            step = row['step']
            if step in (1024, 2048):
                checkpoints[str(step)] = save_checkpoint(adapter, step, protocol, out, torch, parent_record)
            monitor({'stage': 'training', 'completed': step, 'total': 2048})

        summary = train_core.train_2048(runtime, adapter, payload['training_order'], load_step, optimizer, torch, row_sink)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    adapter.eval().requires_grad_(False)
    after = roster.parameter_manifest(torch, adapter)
    write(out / 'adapter-after.json', after)
    if before['manifest_sha256'] == after['manifest_sha256'] or not after['finite']:
        raise ValueError('endpoint unchanged or nonfinite')
    reloaded = load_endpoint(checkpoints['2048'], torch, 2048)
    if roster.parameter_manifest(torch, reloaded) != after:
        raise ValueError('saved endpoint differs from trained state')
    del reloaded
    write(out / 'training-summary.json', {**summary, 'checkpoints': checkpoints,
        'first_block_parity': {'rows': 512, 'atol': 1e-5, 'maximum_absolute_delta': first_block_maximum_delta,
                               'reference': protocol['first_block_reference'], 'passed': True},
        'endpoint_manifest_sha256': after['manifest_sha256'], 'sole_evaluation_step': 2048,
        'quality_certified': False, 'promotion_allowed': False})
    write(out / 'ENDPOINT-FROZEN.json', {'unix': time.time(), 'checkpoint': checkpoints['2048'],
        'quality_certified': False, 'validation_outcomes_observed': False})
    return checkpoints


def evaluate(runtime: Any, protocol: Any, payload: Any, captures: Any, output: Path,
             checkpoint: Any, label: str, torch: Any, monitor: Any) -> Any:
    import base_driver as base
    import roster_runtime as roster
    import resource_guard as guard
    import transfer_controls as controls
    from mesh_adapter import PositionAwareAdapter
    out = output / label
    out.mkdir()
    candidate = load_endpoint(checkpoint, torch, {'parent': 0, 'reference': 512, 'endpoint': 2048}[label])
    untrained, metadata = controls.build_untrained_control(candidate, PositionAwareAdapter, torch)
    adapters = (candidate, untrained)
    before = [roster.parameter_manifest(torch, adapter) for adapter in adapters]
    write(out / 'adapter-before.json', before)
    write(out / 'default-weight-control.json', metadata)
    subset = [case for case in payload['cases'] if case['id'] in payload['validation_ids']]
    if len(subset) != 64:
        raise ValueError('validation inventory changed')
    with (out / 'measurements.jsonl').open('x') as stream:
        for index, case in enumerate(subset):
            with torch.no_grad():
                row = base.measure_case(runtime, case, protocol, payload, captures, adapters, torch)
            row['endpoint'] = label
            row['checkpoint_sha256'] = checkpoint['sha256']
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()
            monitor({'stage': label, 'completed': index + 1, 'total': 64})
    after = [roster.parameter_manifest(torch, adapter) for adapter in adapters]
    write(out / 'adapter-after.json', after)
    if before != after:
        raise ValueError('evaluation changed frozen adapters')
    del adapters, candidate, untrained
    return {'rows': 64, 'checkpoint': checkpoint, 'measurements': guard.binding(out / 'measurements.jsonl')}


def recipient(protocol: Any, payload: Any, manifest: Any, captures: Any, output: Path,
              torch: Any, transformers: Any, monitor: Any) -> None:
    import roster_runtime as roster
    import mesh_rendering as rendering
    import base_driver as base
    out = output / 'recipient'
    out.mkdir()
    runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, 'phi3', 'cuda:0')
    before = roster.parameter_manifest(torch, runtime.model)
    write(out / 'parameter-before.json', before)
    try:
        checkpoints = train(runtime, protocol, payload, manifest, captures, out, torch, monitor)
        # This file must precede every validation row, even for the parent endpoint.
        if not (out / 'training/ENDPOINT-FROZEN.json').is_file():
            raise ValueError('validation before endpoint freeze')
        candidates = [('parent', checkpoints['0']), ('reference', protocol['reference_checkpoint']), ('endpoint', checkpoints['2048'])]
        results = {label: evaluate(runtime, protocol, payload, captures, out, checkpoint, label, torch, monitor)
                   for label, checkpoint in candidates}
        base.frozen_after(torch, runtime, before, out / 'parameter-after.json')
        for capture in captures.values():
            check(capture['file'])
        write(out / 'result.json', {'models_frozen': True, 'source_files_unchanged': True,
            'results': results, 'quality_certified': False, 'promotion_allowed': False})
    except BaseException as error:
        write(out / 'stage-error.json', {'error': str(error), 'traceback': traceback.format_exc()})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        base.cleanup(torch, runtime, out / 'cleanup.json')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({'validated': True, 'gpu_started': False, 'protocol_sha256': args.protocol_sha256}))
        return
    import resource_guard as guard
    lock = Path(protocol['lock']['path']).open('r+')
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol['lock']['device'], protocol['lock']['inode']):
        raise ValueError('persistent lock replaced')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol['output_root']) / 'run-v1'
    guard.ROOT = Path(protocol['output_root'])
    created = False
    try:
        admission = guard.resources(protocol, admission=True)
        output.mkdir(exist_ok=False)
        created = True
        write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(),
            'protocol_sha256': args.protocol_sha256, 'admission': admission})
        os.environ.update({'CUDA_VISIBLE_DEVICES': protocol['cuda']['gpu_uuid'], 'USE_TF': '0', 'USE_FLAX': '0',
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
        import torch
        import transformers
        import base_driver as base
        for key, name in CODE_FILES.items():
            if key in ('driver', 'launch'):
                continue
            module = importlib.import_module(name[:-3])
            if module.__file__ is None or Path(module.__file__).resolve() != check(protocol['code'][key]).resolve():
                raise ValueError('loaded module is not bound')
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(protocol['cuda']['allocator_limit_bytes'] / total, 0)
        torch.manual_seed(protocol['seed'])
        write(output / 'runtime-controls.json', {'torch': torch.__version__,
            'cuda': torch.version.cuda, 'gpu_uuid': os.environ['CUDA_VISIBLE_DEVICES'],
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'tf32': torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'fp16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            'fp16_accumulation': torch.backends.cuda.matmul.allow_fp16_accumulation,
            'allocator_limit_bytes': protocol['cuda']['allocator_limit_bytes']})
        manifest = json.loads(check(protocol['manifest']).read_text())
        import shutil
        projected = sum(case['render_checks']['qwen3']['prefix_tokens'] * 36 * 2048 * 4 for case in payload['cases'])
        projected += 3 * 400000000 + (512 << 20)
        if shutil.disk_usage(output).free < projected + protocol['cuda']['disk_reserve_bytes']:
            raise ValueError('capture/checkpoint disk budget exceeds reserve')
        write(output / 'disk-budget.json', {'projected_bytes': projected, 'free_bytes': shutil.disk_usage(output).free})
        with (output / 'resource-observations.jsonl').open('x') as stream:
            stage = 'source'
            phase_start = time.monotonic()
            def monitor(progress: Any) -> None:
                if time.monotonic() - phase_start > protocol['stage_timeout_seconds'][stage]:
                    raise TimeoutError(f'{stage} time budget exhausted')
                stream.write(json.dumps({'unix': time.time(), 'progress': progress,
                    'resources': guard.resources(protocol, admission=False)}, sort_keys=True) + '\n')
                stream.flush()
                if progress['completed'] % 16 == 0 or progress['completed'] == progress['total']:
                    print(json.dumps(progress), flush=True)
            captures = base.capture_sources(protocol, payload, manifest, output, torch, transformers, monitor)
            stage, phase_start = 'recipient', time.monotonic()
            guard.resources(protocol, admission=True)
            recipient(protocol, payload, manifest, captures, output, torch, transformers, monitor)
        for record in [*protocol['code'].values(), protocol['manifest'], protocol['data'], protocol['plan'], protocol['checkpoint'], protocol['reference_checkpoint'], protocol['first_block_reference']]:
            check(record)
        write(output / 'result.json', {'schema': 'natural-scale-pilot-result/v1', 'updates': 2048,
            'source_captures': 2112, 'validation_cases_per_endpoint': 64,
            'protocol_sha256': args.protocol_sha256, 'quality_certified': False, 'promotion_allowed': False})
        write(output / 'WORK-COMPLETE.json', {'unix': time.time(), 'pid': os.getpid(), 'result_sha256': sha(output / 'result.json'),
            'protocol_sha256': args.protocol_sha256,
            'quality_certified': False, 'promotion_allowed': False})
    except BaseException as error:
        if created:
            write(output / 'FAILED.json', {'unix': time.time(), 'error': str(error),
                'traceback': traceback.format_exc(), 'quality_certified': False})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
