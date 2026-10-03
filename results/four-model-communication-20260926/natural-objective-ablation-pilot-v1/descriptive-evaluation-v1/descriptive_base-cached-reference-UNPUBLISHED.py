"""Descriptive-only copy of the frozen measurement path; no training."""
from __future__ import annotations

import argparse
import fcntl
import gc
import importlib.metadata
import json
import os
import shutil
from pathlib import Path
import time
import traceback
from typing import Any

import resource_guard as guard

SCHEMA = 'native-relative-transfer-protocol/v1'
HOSTS = {
    'gh200': ('GPU-6921986c-762e-7cca-b03f-abc354e13109', 25085, ['phi3']),
    'h100': ('GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e', 68068, ['phi3', 'granite', 'olmo2']),
}
CHECKPOINT_SHA = '222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137'
DIMENSIONS = {'source_layers': 36, 'source_width': 2048, 'target_layers': 32,
              'target_width': 6144, 'rank': 256, 'residual_rank': 64}
CODE_FILES = {'driver': 'transfer_driver.py', 'launch': 'transfer_launch.py',
              'runtime': 'transfer_runtime.py', 'scoring': 'continuation_scoring.py',
              'controls': 'transfer_controls.py', 'prepare': 'prepare_data.py',
              'roster_runtime': 'roster_runtime.py', 'resource_guard': 'resource_guard.py',
              'mesh_adapter': 'mesh_adapter.py', 'mesh_architectures': 'mesh_architectures.py',
              'mesh_rendering': 'mesh_rendering.py'}
ARMS = ['native_cached', 'mapped_correct_source', 'physical_source_zero',
        'shuffled_source', 'frozen_untrained_mapper']


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if guard.sha(path) != expected:
        raise ValueError('protocol bytes changed')
    protocol = json.loads(path.read_text())
    host = HOSTS.get(protocol.get('worker_id'))
    if (host is None or protocol.get('schema') != SCHEMA
            or protocol.get('source_alias') != 'qwen3'
            or protocol.get('recipient_aliases') != host[2]
            or protocol.get('source_load_dtype') != 'float16'
            or protocol.get('recipient_load_dtype') != 'float16'
            or protocol.get('recipient_execution_dtype') != 'float32'
            or protocol.get('attention') != 'eager'
            or protocol.get('case_count') != 32 or protocol.get('scored_tokens') != 64
            or protocol.get('seed') != 2026093004 or protocol.get('timeout_seconds') != 3600
            or protocol.get('training_authorized') is not False
            or protocol.get('quality_certified') is not False
            or protocol.get('promotion_allowed') is not False
            or protocol.get('arms') != ARMS
            or protocol.get('cuda') != {'device': 'cuda:0', 'gpu_uuid': host[0],
                                       'protected_pid': host[1], **guard.LIMITS}
            or protocol.get('runtime_versions') != guard.VERSIONS):
        raise ValueError('frozen diagnostic contract changed')
    if set(protocol.get('code', {})) != set(CODE_FILES):
        raise ValueError('code dependency closure changed')
    for key, name in CODE_FILES.items():
        if guard.check(protocol['code'][key]).resolve() != Path(__file__).resolve().parent / name:
            raise ValueError('bound implementation differs from the imported sibling')
    for record in [*protocol['code'].values(), protocol['manifest'], protocol['data'], protocol['plan']]:
        guard.check(record)
    if guard.check(protocol['code']['driver']).resolve() != Path(__file__).resolve():
        raise ValueError('active driver not bound')
    if protocol['checkpoint']['sha256'] != CHECKPOINT_SHA or protocol['checkpoint']['bytes'] != 392225205:
        raise ValueError('frozen step4608 checkpoint binding changed')
    if protocol['worker_id'] == 'gh200':
        guard.check(protocol['checkpoint'])
    if {k: importlib.metadata.version(k) for k in guard.VERSIONS} != guard.VERSIONS:
        raise ValueError('runtime versions differ')
    payload = json.loads(guard.check(protocol['data']).read_text())
    import prepare_data
    prepare_data.validate_payload(payload)
    if len(payload['cases']) != 32:
        raise ValueError('case inventory changed')
    return protocol, payload


def checked_render(runtime: Any, case: dict[str, Any], rendering: Any) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case['render_checks'][runtime.alias]
    for key in ('prefix_ids', 'continuation_ids', 'target_ids'):
        values = rendered[key]
        if len(values) != expected[key]['count'] or rendering_sha(values) != expected[key]['sha256']:
            raise ValueError(f'{runtime.alias}: tokenization drift for {case["id"]}/{key}')
    if (len(rendered['prefix_ids']) > 1024
            or len(rendered['prefix_ids']) + len(rendered['continuation_ids']) > 1200):
        raise ValueError('context limit exceeded')
    return rendered


def rendering_sha(value: Any) -> str:
    import roster_runtime
    return roster_runtime.canonical_sha256(value)


def cleanup(torch: Any, runtime: Any, destination: Path) -> None:
    import roster_runtime
    record = roster_runtime._final_cleanup(torch, runtime)
    guard.write(destination, record)
    if not record['strict_zero']:
        raise ValueError('CUDA allocations survived stage cleanup')


def frozen_after(torch: Any, runtime: Any, before: dict[str, Any], out: Path) -> None:
    import roster_runtime
    after = roster_runtime.parameter_manifest(torch, runtime.model)
    guard.write(out, after)
    if not before['finite'] or before != after:
        raise ValueError('frozen model changed or became nonfinite')


def capture_sources(protocol: dict[str, Any], payload: dict[str, Any], manifest: Any,
                    output: Path, torch: Any, transformers: Any, monitor: Any) -> dict[str, Any]:
    import mesh_rendering as rendering
    import roster_runtime as roster
    import continuation_scoring as scoring
    import transfer_runtime as runtime_api
    out = output / 'source'
    out.mkdir()
    projected_bytes = sum(row['render_checks']['qwen3']['prefix_tokens'] * 36 * 2048 * 4
                          for row in payload['cases']) + (64 << 20)
    if shutil.disk_usage(out).free < projected_bytes + protocol['cuda']['disk_reserve_bytes']:
        raise ValueError('source output budget would consume disk reserve')
    guard.write(out / 'disk-budget.json', {'projected_capture_bytes': projected_bytes,
        'free_bytes': shutil.disk_usage(out).free, 'reserve_bytes': protocol['cuda']['disk_reserve_bytes']})
    runtime = runtime_api.SourceRuntime(torch, transformers, rendering, manifest, 'qwen3', 'cuda:0')
    before = roster.parameter_manifest(torch, runtime.model)
    guard.write(out / 'parameter-before.json', before)
    captures = {}
    try:
        for index, case in enumerate(payload['cases']):
            rendered = checked_render(runtime, case, rendering)
            runtime.sync()
            start = time.perf_counter()
            content = runtime_api.capture_source(runtime, rendered)
            runtime.sync()
            seconds = time.perf_counter() - start
            evidence = scoring.validate_prefill(runtime.trace, rendered['prefix_ids'], model_id='qwen3')
            cpu_content = content.detach().cpu()
            del content
            path = out / f'{index:02d}.pt'
            if shutil.disk_usage(out).free < cpu_content.numel() * cpu_content.element_size() + (2 << 20) + protocol['cuda']['disk_reserve_bytes']:
                raise ValueError('source publication would consume disk reserve')
            with path.open('xb') as stream:
                torch.save({'source': cpu_content, 'case_id': case['id'],
                            'article_sha256': case['article_sha256'],
                            'source_geometry': rendered['geometry'],
                            'prefix_ids': rendered['prefix_ids'],
                            'prefix_sha256': rendered['prefix_sha256']}, stream)
            captures[case['id']] = {'file': guard.binding(path), 'shape': list(cpu_content.shape),
                                    'source_only_trace': runtime.trace.copy(), 'prefill_proof': evidence,
                                    'source_prefill_seconds': seconds,
                                    'article_sha256': case['article_sha256']}
            del cpu_content
            monitor({'stage': 'source_capture', 'completed': index + 1, 'total': len(payload['cases'])})
        frozen_after(torch, runtime, before, out / 'parameter-after.json')
        guard.write(out / 'captures.json', captures)
        return captures
    except BaseException as error:
        guard.write(out / 'stage-error.json', {'error': str(error), 'traceback': traceback.format_exc()})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        content = None  # noqa: F841 - release a partial capture before CUDA cleanup
        cleanup(torch, runtime, out / 'cleanup.json')


def load_adapter(protocol: dict[str, Any], manifest: dict[str, Any], torch: Any) -> Any:
    from mesh_adapter import PositionAwareAdapter
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH
    saved = torch.load(guard.check(protocol['checkpoint']), map_location='cpu', weights_only=True)
    if (saved.get('step') != 4608 or saved.get('dimensions') != DIMENSIONS
            or saved.get('schema') != 'mesh-directed-adapter/v2'
            or saved.get('position_feature_schema') != POSITION_FEATURE_SCHEMA
            or saved.get('position_feature_width') != POSITION_FEATURE_WIDTH
            or saved['provenance']['source_identity'] != manifest['models']['qwen3']['identity']
            or saved['provenance']['target_identity'] != manifest['models']['phi3']['identity']):
        raise ValueError('adapter lineage/schema differs')
    adapter = PositionAwareAdapter(**saved['dimensions']).to('cuda:0')
    adapter.load_state_dict(saved['state_dict'], strict=True)
    adapter.eval().requires_grad_(False)
    if any(t.is_floating_point() and not bool(torch.isfinite(t).all()) for t in adapter.state_dict().values()):
        raise ValueError('nonfinite adapter')
    if bool((adapter.x_scale <= 0).any()) or bool((adapter.y_scale <= 0).any()):
        raise ValueError('invalid normalization scales')
    return adapter


def measure_case(runtime: Any, case: dict[str, Any], protocol: dict[str, Any], payload: Any,
                 captures: Any, adapters: Any, torch: Any) -> dict[str, Any]:
    import mesh_rendering as rendering
    import mesh_architectures as architectures
    import mesh_adapter
    import continuation_scoring as scoring
    import transfer_controls as controls
    import transfer_runtime as runtime_api
    import roster_runtime as roster
    rendered = checked_render(runtime, case, rendering)
    scoring.validate_target_ids(rendered['continuation_ids'], rendered['target_ids'])
    native = runtime_api.continuation_logits(runtime, rendered, purpose='native_full')
    native_trace = runtime.trace.copy()
    native_proof = scoring.validate_execution(native_trace, len(rendered['prefix_ids']),
        rendered['continuation_ids'], execution_kind='native_full', prefix_ids=rendered['prefix_ids'],
        model_id=runtime.alias, purpose='native_full')
    native_sha, native_finite = roster._tensor_digest(torch, native)
    if not native_finite:
        raise ValueError('nonfinite native logits')
    cache = runtime_api.prefix_cache(runtime, rendered, purpose='native_prefix')
    prefix_trace = runtime.trace.copy()
    scoring.validate_prefill(prefix_trace, rendered['prefix_ids'], model_id=runtime.alias, purpose='native_prefix')
    cached = runtime_api.continuation_logits(runtime, rendered, cache, purpose='native_cached')
    cached_trace = runtime.trace.copy()
    scoring.validate_execution(cached_trace, len(rendered['prefix_ids']), rendered['continuation_ids'],
        execution_kind='cached_suffix', model_id=runtime.alias, purpose='native_cached')
    parity_metrics = scoring.score_logits(native, cached, rendered['target_ids'], torch)
    reference_metrics = scoring.score_logits(cached, cached, rendered['target_ids'], torch)
    reference_sha, reference_finite = roster._tensor_digest(torch, cached)
    if not reference_finite:
        raise ValueError('nonfinite native cached reference logits')
    parity = {'maximum_abs_logit_delta': float((native - cached).abs().max()),
              'exact_argmax': bool(torch.equal(native.argmax(-1), cached.argmax(-1))),
              'maximum_abs_nll_delta': abs(parity_metrics['nll_delta']),
              'kl': parity_metrics['kl_native_to_arm']}
    parity['passed'] = (parity['maximum_abs_nll_delta'] <= protocol['parity']['nll_tolerance']
                         and abs(parity['kl']) <= protocol['parity']['kl_tolerance']
                         and parity['exact_argmax'])
    arms = {'native_cached': {'metrics': reference_metrics, 'trace': cached_trace, 'parity': parity}}
    del cached, cache
    parity['original_strict_gate_passed'] = parity['passed']
    if adapters is not None:
        parent, untrained = adapters
        captured = captures[case['id']]
        saved = torch.load(guard.check(captured['file']), map_location='cpu', weights_only=True)
        if saved['case_id'] != case['id'] or saved['article_sha256'] != case['article_sha256']:
            raise ValueError('source capture case binding changed')
        source = saved['source'].to('cuda:0')
        plan = rendering.alignment_plan(saved['source_geometry'], rendered['geometry'], device='cuda:0')
        wrong_id = payload['wrong_source_ids'][case['id']]
        wrong_saved = torch.load(guard.check(captures[wrong_id]['file']), map_location='cpu', weights_only=True)
        if wrong_saved['case_id'] != wrong_id or wrong_saved['article_sha256'] == saved['article_sha256']:
            raise ValueError('wrong-source control is not a different bound article')
        selected = None
        for arm in ARMS[1:]:
            selected = parent
            control = {'source_case_id': case['id'], 'source_file': captured['file']}
            if arm == 'physical_source_zero':
                arm_source, extra = controls.physical_zero(source, torch)
                control.update(extra)
            elif arm == 'shuffled_source':
                arm_source, extra = controls.resample_wrong_source(wrong_saved['source'].to('cuda:0'), source.shape[1], torch)
                control.update(extra)
                control.update({'source_case_id': wrong_id, 'source_file': captures[wrong_id]['file'],
                                'binding': next(row for row in payload['wrong_source_evidence'] if row['case_id'] == case['id']),
                                'alignment_geometry': 'correct-source geometry after donor token-axis resampling'})
            else:
                arm_source = source
                if arm == 'frozen_untrained_mapper':
                    selected = untrained
            runtime.sync()
            start = time.perf_counter()
            mapped = mesh_adapter.map_content(selected, arm_source, plan)
            cache = architectures.content_to_cache(mapped, runtime.model)
            runtime.sync()
            map_seconds = time.perf_counter() - start
            logits = runtime_api.continuation_logits(runtime, rendered, cache, purpose=arm)
            trace = runtime.trace.copy()
            proof = scoring.validate_execution(trace, len(rendered['prefix_ids']), rendered['continuation_ids'],
                execution_kind='cached_suffix', model_id=runtime.alias, purpose=arm)
            arms[arm] = {'metrics': scoring.score_logits(cached, logits, rendered['target_ids'], torch),
                         'trace': trace, 'suffix_only_proof': proof, 'control': control,
                         'alignment_and_adapter_frozen': True, 'map_and_cache_seconds': map_seconds}
            del logits, cache, mapped, arm_source
        del source, plan, saved, wrong_saved, selected, parent, untrained
    return {'case_id': case['id'], 'article_sha256': case['article_sha256'],
            'prefix_bucket': case['prefix_bucket'], 'model': runtime.alias,
            'prefix_tokens': len(rendered['prefix_ids']), 'scored_tokens': 64,
            'target_ids': rendered['target_ids'], 'target_ids_sha256': rendering_sha(rendered['target_ids']),
            'native_logits_sha256': native_sha, 'native_argmax': native.argmax(-1).cpu().tolist(),
            'native_full_nll': parity_metrics['native_nll'],
            'distribution_reference': 'native_cached_prefix_suffix',
            'distribution_reference_logits_sha256': reference_sha,
            'distribution_reference_argmax': cached.argmax(-1).cpu().tolist(),
            'native_nll': reference_metrics['native_nll'], 'native_trace': native_trace,
            'native_proof': native_proof, 'native_prefix_trace': prefix_trace,
            'arms': arms, 'quality_certified': False}


def evaluate_model(protocol: Any, payload: Any, manifest: Any, output: Path, alias: str,
                   captures: Any, torch: Any, transformers: Any, monitor: Any) -> dict[str, Any]:
    import roster_runtime as roster
    import mesh_rendering as rendering
    import transfer_controls as controls
    from mesh_adapter import PositionAwareAdapter
    out = output / alias
    out.mkdir()
    runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, alias, 'cuda:0')
    before = roster.parameter_manifest(torch, runtime.model)
    guard.write(out / 'parameter-before.json', before)
    adapters = None
    parent = untrained = None
    adapter_before = None
    try:
        if captures is not None:
            parent = load_adapter(protocol, manifest, torch)
            untrained, metadata = controls.build_untrained_control(parent, PositionAwareAdapter, torch)
            adapters = (parent, untrained)
            del parent, untrained
            adapter_before = [roster.parameter_manifest(torch, a) for a in adapters]
            guard.write(out / 'adapter-before.json', adapter_before)
            guard.write(out / 'untrained-control.json', metadata)
        with (out / 'measurements.jsonl').open('x') as stream:
            for index, case in enumerate(payload['cases']):
                with torch.no_grad():
                    row = measure_case(runtime, case, protocol, payload, captures, adapters, torch)
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
                stream.flush()
                monitor({'stage': alias, 'completed': index + 1, 'total': len(payload['cases'])})
        frozen_after(torch, runtime, before, out / 'parameter-after.json')
        if adapters is not None:
            after = [roster.parameter_manifest(torch, a) for a in adapters]
            guard.write(out / 'adapter-after.json', after)
            if adapter_before != after:
                raise ValueError('frozen adapter changed')
        return {'rows': 32, 'measurements': guard.binding(out / 'measurements.jsonl'),
                'frozen': True, 'quality_certified': False}
    except BaseException as error:
        guard.write(out / 'stage-error.json', {'error': str(error), 'traceback': traceback.format_exc()})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        adapters = None
        parent = untrained = None
        gc.collect()
        cleanup(torch, runtime, out / 'cleanup.json')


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
        guard.write(output / 'RUN.json', {'pid': os.getpid(), 'unix': time.time(),
                    'protocol_sha256': args.protocol_sha256, 'admission': admission})
        os.environ.update({'CUDA_VISIBLE_DEVICES': protocol['cuda']['gpu_uuid'],
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'USE_TF': '0', 'USE_FLAX': '0',
            'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
        import torch
        import transformers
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
        guard.write(output / 'runtime-controls.json', {'torch': torch.__version__,
            'cuda': torch.version.cuda, 'gpu_uuid': os.environ['CUDA_VISIBLE_DEVICES'],
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'tf32': torch.backends.cuda.matmul.allow_tf32,
            'fp16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            'fp16_accumulation': torch.backends.cuda.matmul.allow_fp16_accumulation})
        manifest = json.loads(guard.check(protocol['manifest']).read_text())
        with (output / 'resource-observations.jsonl').open('x') as stream:
            def monitor(progress: dict[str, Any]) -> None:
                stream.write(json.dumps({'unix': time.time(), 'progress': progress,
                    'resources': guard.resources(protocol, admission=False)}, sort_keys=True) + '\n')
                stream.flush()
                print(json.dumps(progress), flush=True)
            captures = None
            if protocol['worker_id'] == 'gh200':
                captures = capture_sources(protocol, payload, manifest, output, torch, transformers, monitor)
            models = {}
            for alias in protocol['recipient_aliases']:
                guard.resources(protocol, admission=True)
                models[alias] = evaluate_model(protocol, payload, manifest, output, alias,
                    captures, torch, transformers, monitor)
        for record in [*protocol['code'].values(), protocol['manifest'], protocol['data'], protocol['plan']]:
            guard.check(record)
        if protocol['worker_id'] == 'gh200':
            guard.check(protocol['checkpoint'])
        guard.write(output / 'result.json', {'worker_id': protocol['worker_id'], 'models': models,
            'protocol_sha256': args.protocol_sha256, 'training_performed': False,
            'quality_certified': False, 'promotion_allowed': False})
        guard.write(output / 'DONE.json', {'unix': time.time(), 'pid': os.getpid(),
            'result_sha256': guard.sha(output / 'result.json'), 'quality_certified': False})
    except BaseException as error:
        if created:
            guard.write(output / 'FAILED.json', {'unix': time.time(), 'pid': os.getpid(),
                'error': str(error), 'traceback': traceback.format_exc(), 'quality_certified': False})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
