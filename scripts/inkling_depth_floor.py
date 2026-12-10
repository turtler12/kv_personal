"""Measure actual donor visits without mapping; early sampler outputs are discarded."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_depth_transfer import DEPTHS, validate_steps
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'output', 'model', 'engine-config'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--tp', type=int, default=8)
    parser.add_argument('--max-model-len', type=int, default=262145)
    parser.add_argument('--chunk', type=int, default=8192)
    parser.add_argument('--depths', type=int, nargs='+', default=[48, 24, 12, 6])
    parser.add_argument('--gpu-memory-utilization', type=float, default=.9)
    args = parser.parse_args()
    _require(set(args.depths) <= DEPTHS and args.chunk in (4096, 8192, 16384), 'invalid floor configuration')
    args.batch_tokens = 1024
    rows = json.loads(args.inputs.read_text())
    plan = pilot.prepare_raw(rows, kind='latency')
    args.output.mkdir(parents=True, exist_ok=False)
    settings = pilot.engine_kwargs(args, args.output, plan)
    settings.update(max_num_batched_tokens=args.chunk, worker_extension_cls='kvt_vllm.inkling_depth_transfer.DepthWorker')
    from vllm import LLM

    llm = LLM(**settings)
    placements = llm.collective_rpc('inkling_placement')
    _require(all(not p['actual_enable_prefix_caching'] and p['actual_max_num_batched_tokens'] == args.chunk
                 for p in placements), 'actual engine controls differ')
    atomic_write(args.output/'deployment.json', dict(settings=settings, placements=placements,
                                                     inputs_sha256=digest(rows), early_outputs_discarded=True))
    records = []
    for depth in args.depths:
        llm.collective_rpc('inkling_depth_mode', args=(depth,))
        pilot.native_generate(llm, rows[0]['input_ids'][:128], dict(temperature=0, seed=42, max_tokens=1))
        for row in rows:
            llm.collective_rpc('inkling_depth_mode', args=(depth,))
            start = time.perf_counter()
            output = pilot.native_generate(llm, row['input_ids'], dict(temperature=0, seed=42, max_tokens=1))
            seconds = time.perf_counter()-start
            traces = validate_steps(llm.collective_rpc('inkling_depth_steps'), args.tp, len(row['input_ids']), depth)
            _require(list(output.prompt_token_ids) == row['input_ids'], 'input positions changed')
            result = dict(uid=row['id'], depth=depth, prompt_tokens=len(row['input_ids']),
                          input_ids_sha256=digest(row['input_ids']), seconds=seconds, donor_step_trace=traces,
                          early_sampler_discarded=depth<48, status='ok')
            records.append(result)
            atomic_write(args.output/(digest([row['id'], depth])+'.json'), result)
            print(json.dumps({k:v for k,v in result.items() if k!='donor_step_trace'}), flush=True)
    cells = [dict(depth=d, prompt_tokens=n, median_seconds=median(r['seconds'] for r in records
                                                                if r['depth']==d and r['prompt_tokens']==n))
             for d in args.depths for n in sorted({r['prompt_tokens'] for r in records})]
    atomic_write(args.output/'summary.json', dict(complete=True, records=records, cells=cells,
                    scope='native generate to discarded sampler token; no capture/map/handoff; mode+trace RPCs outside timing',
                    quality_claim=False, end_to_end_transfer=False))


if __name__ == '__main__':
    main()
