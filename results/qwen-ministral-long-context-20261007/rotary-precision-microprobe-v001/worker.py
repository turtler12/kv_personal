"""Frozen no-model-weights rotary precision microprobe; no scientific pass claim."""
import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

CONFIG_SHA = 'b1897778395bb1795489a048ebde2e6d216eee21014ce9c18193d15f097454a6'
MODULE_SHA = '8c90d112715f4aa70b47d2d43c88e119a457c90c4ff6f11131492504447e52d9'
FIXED = dict(schema='rotary-precision-microprobe-v001', scope='rotary_only_no_model_weights',
             policies=['high', 'highest'], repeats=2, prefix_length=32557, suffix_length=57,
             decode_count=9, cuda_device='cuda:1', cuda_visible_devices='0,1',
             config_sha256=CONFIG_SHA, module_sha256=MODULE_SHA,
             max_cuda_allocated_bytes=1073741824, max_artifact_bytes=536870912,
             max_group_rss_bytes=4294967296, max_wall_seconds=120,
             buffer_conditions=['constructor','bf16_sensitivity'], buffer_actual_loaded_model_dtype_known=False,
             models_loaded=False, source_weights_loaded=False, training_updates=0, final_evaluated=False,
             native_gate_attempt=False, scientific_transfer_success=False)
INTERPRETATION = ('This module-only diagnostic cannot pass a native-reconstruction or transfer gate. '
                  'All-equal results close only the tested rotary-policy effect; discrepancies require a separate fresh design. '
                  'Buffer-BF16 is a sensitivity arm, not a claim about loaded-LM buffer dtype.')


def require(condition, message):
    if not condition:
        raise ValueError(message)



PRECISION_ENVIRONMENT_KEYS = (
    'NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
    'CUBLAS_WORKSPACE_CONFIG', 'CUBLASLT_WORKSPACE_SIZE',
    'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'CUDA_LAUNCH_BLOCKING',
)


def precision_environment():
    return {name: os.environ.get(name) for name in PRECISION_ENVIRONMENT_KEYS}


def reject_precision_overrides():
    # Presence matters: even an empty override is not part of the frozen comparison.
    require('NVIDIA_TF32_OVERRIDE' not in os.environ,
            'NVIDIA_TF32_OVERRIDE is present; refusing to alter or run with a forced TF32 override')


def precision_readback(torch):
    """Read legacy runtime flags without setting any backend or new precision API."""
    return dict(environment=precision_environment(),
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cuda_matmul_allow_fp16_reduced_precision_reduction=bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                cuda_matmul_allow_bf16_reduced_precision_reduction=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                deterministic_algorithms_enabled=bool(torch.are_deterministic_algorithms_enabled()),
                default_dtype=str(torch.get_default_dtype()), cuda_runtime_version=torch.version.cuda)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def validate_design(design):
    for key, value in FIXED.items():
        require(design.get(key) == value and type(design.get(key)) is type(value), 'frozen design mismatch: ' + key)
    require(isinstance(design.get('config_path'), str) and Path(design['config_path']).is_absolute(), 'absolute local config_path required')
    expected_resources = dict(primary_tensor_bytes=400816128, position_bytes=4175168, reserve_bytes=67108864, estimated_with_reserve_bytes=472100160)
    require(design.get('resources') == expected_resources, 'frozen artifact estimate mismatch')
    return design


def segments(prefix, suffix, decode_count):
    require(all(type(n) is int and n > 0 for n in (prefix, suffix, decode_count)), 'positive integer segment lengths required')
    total = prefix + suffix
    return [('full', 0, total), ('prefix', 0, prefix), ('suffix', prefix, total)] + [
        ('decode-%02d' % index, total + index, total + index + 1) for index in range(decode_count)]


def artifact_bytes(root):
    return sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file())


def check_limits(root, limit, allocated=0, allocated_limit=None):
    size = artifact_bytes(root)
    require(size <= limit, 'artifact byte cap exceeded')
    if allocated_limit is not None:
        require(allocated <= allocated_limit, 'CUDA allocated byte cap exceeded')
    return size


def install_guards(output):
    """Defense in depth: block network and common LM-weight files, including open()."""
    output = Path(output).resolve()
    def guard(event, args):
        if event.startswith('socket.') or event in ('urllib.Request',):
            raise RuntimeError('network forbidden by rotary-only scope')
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            name = path.name.lower()
            if name.endswith(('.safetensors', '.bin', '.ckpt')) or 'pytorch_model' in name:
                raise RuntimeError('LM weight file forbidden: ' + name)
            if name.endswith(('.pt', '.pth')) and output not in path.resolve().parents:
                raise RuntimeError('external tensor/weight file forbidden: ' + name)
    sys.addaudithook(guard)


def compare_tensor(a, b):
    import torch
    require(a.shape == b.shape and a.dtype == b.dtype, 'comparison shape/dtype mismatch')
    require(bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), 'nonfinite comparison tensor')
    delta = (a.float() - b.float()).abs()
    return dict(equal=bool(torch.equal(a, b)), different_elements=int(torch.count_nonzero(a != b)),
                max_abs=float(delta.max()) if delta.numel() else 0.0, shape=list(a.shape), dtype=str(a.dtype))


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def rotary_record(rotary, positions, dummy, torch):
    """Capture actual dispatched FP32 BMM output; recompute explicit BMM separately."""
    from torch.utils._python_dispatch import TorchDispatchMode
    captured = []
    class CaptureBMM(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.bmm.default:
                captured.append(dict(left=args[0].detach().clone(), right=args[1].detach().clone(),
                                     output=result.detach().clone()))
            return result
    before = {name: value.detach().clone() for name, value in rotary.named_buffers()}
    with torch.no_grad(), CaptureBMM():
        cosine, sine = rotary(dummy, positions)
    require(len(captured) == 1, 'expected exactly one frequency BMM in pinned rotary forward')
    event = captured[0]
    require(event['output'].dtype == torch.float32, 'actual frequency BMM must be FP32')
    require(cosine.dtype == sine.dtype == torch.bfloat16, 'returned trig tensors must be BF16')
    explicit_left = rotary.inv_freq[None, :, None].float().expand(positions.shape[0], -1, 1).to(dummy.device)
    explicit_right = positions[:, None, :].float()
    require(torch.equal(event['left'], explicit_left) and torch.equal(event['right'], explicit_right), 'actual BMM operands differ from independent buffer/positions construction')
    explicit = torch.bmm(explicit_left, explicit_right)
    # Preserve original module buffer dtype: only forward operands become FP32.
    original_inv = getattr(rotary, 'original_inv_freq', None)
    require(original_inv is not None, 'pinned rotary original_inv_freq missing')
    return dict(positions=positions.detach().cpu(), position_stride=list(positions.stride()),
                attention_scaling=float(rotary.attention_scaling),
                inv_freq=rotary.inv_freq.detach().cpu().clone(), original_inv_freq=original_inv.detach().cpu().clone(),
                buffers_before={k:v.cpu() for k,v in before.items()},
                actual_bmm_operand_shapes=[list(event['left'].shape), list(event['right'].shape)],
                actual_bmm_operand_strides=[list(event['left'].stride()), list(event['right'].stride())],
                frequencies_fp32=event['output'].transpose(1, 2).cpu(),
                explicit_bmm_comparison=dict(**compare_tensor(event['output'], explicit),
                                             actual_sha256=tensor_hash(event['output']), explicit_sha256=tensor_hash(explicit)),
                cos_bf16=cosine.detach().cpu(), sin_bf16=sine.detach().cpu())


def policy_run(design, output):
    reject_precision_overrides()
    install_guards(output)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1', 'unexpected CUDA visibility')
    require(sha(design['config_path']) == CONFIG_SHA, 'config bytes changed')
    import torch
    module = importlib.import_module('transformers.models.ministral3.modeling_ministral3')
    require(sha(inspect.getfile(module)) == MODULE_SHA, 'pinned rotary module bytes changed')
    config_module = importlib.import_module('transformers.models.ministral3.configuration_ministral3')
    raw_config = read(design['config_path'])
    config = config_module.Ministral3Config(**raw_config['text_config'])
    require(config.head_dim == 128, 'artifact geometry requires pinned head_dim 128')
    position_count = (2 * (design['prefix_length'] + design['suffix_length']) + design['decode_count']) * 2 * 2 * 2
    require(position_count * (64 * 4 + 2 * 128 * 2) == design['resources']['primary_tensor_bytes']
            and position_count * 8 == design['resources']['position_bytes'], 'independently recomputed artifact estimate differs')
    require(torch.get_default_dtype() == torch.float32, 'constructor default dtype differs from FP32')
    policy = os.environ['ROTARY_PROBE_CHILD_POLICY']
    require(policy in design['policies'], 'unexpected child policy')
    torch.set_float32_matmul_precision(policy)
    require(torch.get_float32_matmul_precision() == policy, 'precision setting not applied')
    runtime_before = precision_readback(torch)
    device = torch.device(design['cuda_device'])
    torch.cuda.set_device(device)
    require(torch.cuda.current_device() == 1, 'wrong active CUDA device')
    torch.cuda.reset_peak_memory_stats(device)
    probe = module.Ministral3RotaryEmbedding(config, device=device)
    initial_dtype = probe.inv_freq.dtype
    del probe
    arms = ['constructor'] + (['bf16_sensitivity'] if initial_dtype == torch.float32 else [])
    records = []
    dummy = torch.empty((1, 1, 1), device=device, dtype=torch.bfloat16)
    for arm in arms:
        for repeat in range(design['repeats']):
            rotary = module.Ministral3RotaryEmbedding(config, device=device)
            require(rotary.inv_freq.dtype == initial_dtype, 'constructor buffer dtype changed')
            if arm == 'bf16_sensitivity':
                rotary.inv_freq = rotary.inv_freq.to(dtype=torch.bfloat16)
                rotary.original_inv_freq = rotary.original_inv_freq.to(dtype=torch.bfloat16)
            for name, start, end in segments(design['prefix_length'], design['suffix_length'], design['decode_count']):
                positions = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
                value = rotary_record(rotary, positions, dummy, torch)
                path = output / ('%s-repeat%d-%s.pt' % (arm, repeat, name))
                require(not path.exists(), 'tensor artifact exists')
                torch.save(value, path)
                peak = torch.cuda.max_memory_allocated(device)
                size = check_limits(output.parent, design['max_artifact_bytes'], peak, design['max_cuda_allocated_bytes'])
                records.append(dict(arm=arm, repeat=repeat, segment=name, start=start, end=end,
                                    path=path.name, sha256=sha(path), bytes=path.stat().st_size,
                                    position_shape=list(positions.shape), position_stride=list(positions.stride()),
                                    actual_inv_freq_dtype=str(value['inv_freq'].dtype)))
                del value, positions
            del rotary
    torch.cuda.synchronize(device)
    runtime_after = precision_readback(torch)
    require(runtime_after == runtime_before, 'precision environment or runtime readback changed during child')
    return dict(status='complete', policy=policy, records=records, initial_inv_freq_dtype=str(initial_dtype),
                precision_runtime_before=runtime_before, precision_runtime_after=runtime_after,
                effective_rope_parameters=config.rope_parameters, default_dtype=str(torch.get_default_dtype()), cuda_device=str(device),
                max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device), artifact_bytes=size,
                module_sha256=MODULE_SHA, config_sha256=CONFIG_SHA, torch_version=torch.__version__,
                float32_matmul_precision=torch.get_float32_matmul_precision(), interpretation=INTERPRETATION)


def compare_outputs(design, output):
    import torch
    require(not torch.cuda.is_initialized(), 'parent must not initialize CUDA')
    torch.set_num_threads(2)
    policies = {policy: read(output / policy / 'child-result.json') for policy in design['policies']}
    fields = ('frequencies_fp32', 'cos_bf16', 'sin_bf16', 'inv_freq', 'original_inv_freq')
    rows = []
    for policy, result in policies.items():
        require(result['status'] == 'complete' and len(result['records']) in (24, 48), 'incomplete policy records')
        index = {(r['arm'], r['repeat'], r['segment']):r for r in result['records']}
        def load(record, policy=policy):
            path = output / policy / record['path']
            require(sha(path) == record['sha256'], 'saved tensor hash mismatch')
            return torch.load(path, weights_only=True, map_location='cpu')
        for record in result['records']:
            value = load(record)
            require(tensor_hash(value['frequencies_fp32'].transpose(1, 2)) == value['explicit_bmm_comparison']['actual_sha256'], 'actual frequency hash differs from explicit comparison receipt')
            rows.append(dict(kind='explicit_vs_actual', policy=policy, arm=record['arm'], repeat=record['repeat'], segment=record['segment'],
                             tensors={'frequencies_fp32':value['explicit_bmm_comparison']}))
            require(torch.equal(value['positions'], torch.arange(record['start'], record['end']).unsqueeze(0)), 'actual position values changed')
            if record['repeat'] == 1:
                reference = load(index[(record['arm'], 0, record['segment'])])
                rows.append(dict(kind='repeat', policy=policy, arm=record['arm'], segment=record['segment'], tensors={f:compare_tensor(reference[f],value[f]) for f in fields}))
                del reference
            if record['segment'] in ('prefix', 'suffix'):
                full = load(index[(record['arm'], record['repeat'], 'full')])
                rows.append(dict(kind='full_vs_split', policy=policy, arm=record['arm'], repeat=record['repeat'], segment=record['segment'],
                                 tensors={f:compare_tensor(full[f][:, record['start']:record['end']],value[f]) for f in fields[:3]}))
                del full
            if policy == 'highest':
                low_record = next(r for r in policies['high']['records'] if (r['arm'],r['repeat'],r['segment']) == (record['arm'],record['repeat'],record['segment']))
                low_path = output / 'high' / low_record['path']
                require(sha(low_path) == low_record['sha256'], 'cross-policy tensor hash mismatch')
                low = torch.load(low_path, weights_only=True, map_location='cpu')
                rows.append(dict(kind='cross_policy', arm=record['arm'], repeat=record['repeat'], segment=record['segment'], tensors={f:compare_tensor(low[f],value[f]) for f in fields}))
                del low
            del value
    require(not torch.cuda.is_initialized(), 'parent CUDA was initialized')
    return dict(status='complete', comparisons=rows, all_tested_tensors_equal=all(v['equal'] for r in rows for v in r['tensors'].values()),
                parent_cuda_initialized=False, native_gate_pass_claimed=False, transfer_pass_claimed=False, interpretation=INTERPRETATION)


def parent_run(design_path, design, output):
    started = time.monotonic()
    for policy in design['policies']:
        child_dir = output / policy
        child_dir.mkdir()
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1', ROTARY_PROBE_CHILD_POLICY=policy,
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        command = [sys.executable, str(Path(__file__).resolve()), '--design', str(design_path.resolve()), '--output', str(child_dir.resolve()), '--child-policy', policy]
        with (child_dir / 'stdout.log').open('xb') as stdout, (child_dir / 'stderr.log').open('xb') as stderr:
            completed = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                       timeout=max(1, 112 - (time.monotonic() - started)), check=False)
        require(completed.returncode == 0, 'child policy failed: ' + policy)
    result = compare_outputs(design, output)
    result.update(design_sha256=sha(design_path), worker_sha256=sha(__file__), elapsed_seconds=time.monotonic()-started,
                  artifact_bytes=check_limits(output, design['max_artifact_bytes']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--child-policy', choices=('high','highest'))
    args = parser.parse_args()
    output = args.output
    if args.child_policy:
        require(output.is_dir() and not (output/'child-result.json').exists(), 'child output must be fresh')
        receipt = output/'child-result.json'
    else:
        output.mkdir(parents=True, exist_ok=False)
        receipt = output/'result.json'
    try:
        design = validate_design(read(args.design))
        if args.child_policy:
            require(os.environ.get('ROTARY_PROBE_CHILD_POLICY') == args.child_policy, 'child policy environment mismatch')
            result = policy_run(design, output)
        else:
            result = parent_run(args.design, design, output)
        artifact_root = output.parent if args.child_policy else output
        receipt_bytes = len((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())
        require(artifact_bytes(artifact_root) + receipt_bytes <= design['max_artifact_bytes'], 'artifact cap would be exceeded by receipt')
        write_new(receipt, result)
        check_limits(artifact_root, design['max_artifact_bytes'])
    except Exception as exc:
        if not receipt.exists():
            write_new(receipt, dict(status='failed', exception_type=type(exc).__name__, error=str(exc),
                                   traceback=traceback.format_exc(), precision_environment=precision_environment(), interpretation=INTERPRETATION))
        raise


if __name__ == '__main__':
    main()
