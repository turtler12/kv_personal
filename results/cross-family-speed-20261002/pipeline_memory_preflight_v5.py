"""Exercise maximum-length arm rotation using original development facts only."""
import json
import time
import traceback

import torch

from router.research.real_kv_transfer.cross_family_layer_pipeline import CrossFamilyLayerPipeline
from router.research.real_kv_transfer.cross_family_pipeline_experiment import (
    PIPELINE_CANDIDATES, _measure, _parser, method_calls,
)
from router.research.real_kv_transfer.cross_family_speed_experiments import (
    _check_revision_path, _load_runtime, build_length_diagnostics,
    load_original_protocol, validate_checkpoint,
)


def main():
    args = _parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        with (args.output / name).open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')

    try:
        _check_revision_path(args.source, args.source_revision, 'source')
        _check_revision_path(args.target, args.target_revision, 'target')
        protocol = load_original_protocol(args.original_manifest)
        checkpoint, checkpoint_sha = validate_checkpoint(
            args.checkpoint, protocol, expected_step=args.expected_step)
        runtime = _load_runtime(args, checkpoint)
        del checkpoint
        case = build_length_diagnostics(
            protocol['splits']['dev'], runtime.target_tokenizer,
            lengths=(8192,), count_per_length=1)[0]
        write('manifest.json', {
            'case': case, 'checkpoint_sha256': checkpoint_sha,
            'protocol_artifact_sha256': protocol['artifact_sha256'],
            'scope': '8K memory admission and parity diagnostic on original development facts; no held-out outcomes or selection',
        })
        pipelines = {
            name: CrossFamilyLayerPipeline(runtime,
                group_size=int(name.split('_')[0].removeprefix('group')),
                mapper_precision=name.split('_')[1])
            for name in PIPELINE_CANDIDATES
        }
        calls = method_calls(runtime, pipelines)
        sequence = []
        for name in PIPELINE_CANDIDATES:
            sequence.extend([(name, False), ('original_serial', False),
                ('native', False), ('serial_tf32', False), (name, True),
                ('original_serial', False)])
        rows = []
        with (args.output / 'rows.jsonl').open('x') as stream:
            for index, (method, source_zero) in enumerate(sequence):
                runtime.sync()
                for device in (0, 1):
                    torch.cuda.reset_peak_memory_stats(device)
                measured, logits = _measure(runtime, calls[method], case['prefix'],
                    case['suffix'], source_zero=source_zero,
                    max_new_tokens=args.max_new_tokens,
                    release_completed=lambda: [p.release_completed() for p in pipelines.values()])
                if not measured['finite_logits']:
                    raise RuntimeError(f'Nonfinite logits in preflight {method}')
                row = {**measured, 'index': index, 'method': method,
                    'source_zero': source_zero,
                    'peak_allocated_bytes': [torch.cuda.max_memory_allocated(d) for d in (0, 1)],
                    'live_allocated_bytes': [torch.cuda.memory_allocated(d) for d in (0, 1)],
                    'retained_requests': {name: len(p._inflight) for name, p in pipelines.items()}}
                if any(row['retained_requests'].values()):
                    raise RuntimeError(f'Completed request buffers still retained: {row}')
                rows.append(row)
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                print(json.dumps(row), flush=True)
                del logits
        reference = next(row for row in rows if row['method'] == 'original_serial')
        parity = all((row['generated_tokens'], row['terminated']) ==
            (reference['generated_tokens'], reference['terminated'])
            for row in rows if not row['source_zero'] and row['method'] != 'native')
        if not parity:
            raise RuntimeError('8K development arm rotation changed generated tokens/EOS')
        write('DONE.json', {'time': time.time(), 'checkpoint_sha256': checkpoint_sha,
            'rows': len(rows), 'memory_rotation_passed': True, 'serial_behavior_exact': parity})
    except BaseException as exc:
        write('FAILED.json', {'time': time.time(), 'error': repr(exc),
            'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
