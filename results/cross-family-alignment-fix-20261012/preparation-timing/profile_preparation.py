"""Measure real prefix metadata preparation on CPU, with no model/GPU inference."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import time

import torch
from transformers import AutoTokenizer

from benchmark_alignment import cross_family_preprocessing as preprocessing

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def summarize(rows, group):
    # Repeats are not independent documents: collapse each case first.
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row[group]][row['case']].append(row)
    metrics = ('source_tokenization_ms', 'target_tokenization_ms', 'alignment_ms',
               'cold_preparation_ms', 'cached_metadata_ms', 'other_preparation_ms')
    result = {}
    for label, cases in grouped.items():
        medians = {key: [statistics.median(r[key] for r in repeats)
                         for repeats in cases.values()] for key in metrics}
        all_rows = [r for repeats in cases.values() for r in repeats]
        result[label] = {
            'cases': len(cases), 'observations': len(all_rows),
            'target_prefix_token_range': [min(r['target_tokens'] for r in all_rows),
                                          max(r['target_tokens'] for r in all_rows)],
            'median_ms': {key: statistics.median(values) for key, values in medians.items()},
            'p95_ms': {key: percentile(values, .95) for key, values in medians.items()},
        }
    return result


def main():
    files = json.loads((HERE / 'source-sha256.json').read_text())
    for name, digest in files.items():
        assert sha(HERE / name) == digest, name
    output = HERE / 'observations.jsonl'
    assert not output.exists(), 'Refusing to overwrite a prior run'
    assets = json.loads((ROOT / 'assets.json').read_text())
    run = json.loads((ROOT / 'evaluation-v2/run.json').read_text())
    frozen = json.loads((ROOT / 'prepared-final/manifest.json').read_text())
    cases_path = ROOT / 'prepared-final/cases.jsonl'
    assert sha(cases_path) == frozen['cases_sha256']
    cases = [json.loads(line) for line in cases_path.read_text().splitlines()]
    assert len(cases) == len({c['id'] for c in cases}) == 90
    tokenizers = {role: AutoTokenizer.from_pretrained(assets[role], local_files_only=True)
                  for role in ('source', 'target')}
    for role in tokenizers:
        assert str(Path(assets[role]).resolve()) == run[role + '_path']
        for name, digest in frozen['tokenizer_sha256'][role].items():
            assert sha(Path(assets[role]) / name) == digest, (role, name)

    metadata = {
        'models': run['models'], 'cases_sha256': sha(cases_path), 'code_sha256': files,
        'cpu_model': next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                          if line.startswith('model name')),
        'logical_cpus': os.cpu_count(), 'cpu_affinity_count': len(os.sched_getaffinity(0)),
        'load_average_before': os.getloadavg(), 'platform': platform.platform(),
        'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'transformers': __import__('transformers').__version__,
        'thread_environment': {k: os.environ.get(k) for k in (
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TOKENIZERS_PARALLELISM', 'RAYON_NUM_THREADS')},
        'repeats': 3, 'random_seed': 8127, 'warmup_cases': 3,
        'scope': 'CPU-only metadata preparation with resident tokenizers; no source prefill, mapper, GPU pooling, target cache construction or generation',
        'cache_policy': 'clear metadata before each cold call, then repeat same prefix for cache-hit measurement',
        'timing_policy': 'actual PrefixPreprocessor.prefill(overlap=True) with no-op source callback; cold total includes hashing, source/target encoding, sparse plan, scheduling and cache copies; excludes tokenizer loading and cache.clear()',
        'aggregation': 'median of three repeats per case, then median/p95 across cases; component medians need not sum to total median',
    }
    (HERE / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')

    active = None
    original_encode = preprocessing.PrefixPreprocessor._encode
    original_plan = preprocessing.token_overlap_plan

    def measured_encode(tokenizer, prefix):
        started = time.perf_counter_ns()
        encoded = original_encode(tokenizer, prefix)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        if active is not None:
            role = 'source' if tokenizer is tokenizers['source'] else 'target'
            active[role + '_tokenization_ms'] = elapsed
            active[role + '_tokens'] = len(encoded.ids)
        return encoded

    def measured_plan(*args, **kwargs):
        started = time.perf_counter_ns()
        plan = original_plan(*args, **kwargs)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        if active is not None:
            active['alignment_ms'] = elapsed
            active['edges'] = int(plan.weight.numel())
        return plan

    preprocessing.PrefixPreprocessor._encode = staticmethod(measured_encode)
    preprocessing.token_overlap_plan = measured_plan
    rows = []
    with preprocessing.PrefixPreprocessor(
        tokenizers['source'], tokenizers['target'],
        source_fingerprint=run['models']['source']['revision'],
        target_fingerprint=run['models']['target']['revision'],
        renderer_version='frozen-public-benchmark-v1', alignment='sparse',
    ) as pre, output.open('x') as handle:
        for task in ('qasper', 'hotpotqa', 'longbench_v2'):
            case = next(c for c in cases if c['dataset'] == task)
            pre.clear()
            pre.prefill(case['prefix'], lambda ids: None, overlap=True)
        for repeat in range(3):
            order = cases.copy()
            random.Random(8127 + repeat).shuffle(order)
            for case in order:
                pre.clear()
                active = {'case': case['id'], 'dataset': case['dataset'], 'repeat': repeat}
                started = time.perf_counter_ns()
                prepared, _ = pre.prefill(case['prefix'], lambda ids: None, overlap=True)
                active['cold_preparation_ms'] = (time.perf_counter_ns() - started) / 1e6
                row, active = active, None
                row['other_preparation_ms'] = row['cold_preparation_ms'] - sum(
                    row[key] for key in ('source_tokenization_ms', 'target_tokenization_ms', 'alignment_ms'))
                assert row['other_preparation_ms'] >= 0
                assert prepared.plan.target_tokens == row['target_tokens']
                assert prepared.plan.source_tokens == row['source_tokens']
                before = dict(pre.stats)
                started = time.perf_counter_ns()
                cached, _ = pre.prefill(case['prefix'], lambda ids: None, overlap=True)
                row['cached_metadata_ms'] = (time.perf_counter_ns() - started) / 1e6
                assert pre.stats['hits'] == before['hits'] + 1
                assert pre.stats['misses'] == before['misses']
                assert torch.equal(prepared.plan.weight, cached.plan.weight)
                row['token_bucket'] = next(label for cap, label in (
                    (2048, 'up-to-2K'), (4096, '2K-4K'), (8192, '4K-8K'),
                    (16384, '8K-16K'), (32768, '16K-32K')) if row['target_tokens'] <= cap)
                handle.write(json.dumps(row) + '\n')
                handle.flush()
                rows.append(row)
                if len(rows) % 30 == 0:
                    print(json.dumps({'completed': len(rows), 'expected': 270}), flush=True)
    assert len(rows) == 270
    assert set(Counter(r['case'] for r in rows).values()) == {3}
    report = {'observations': len(rows), 'cases': len(cases),
              'by_dataset': summarize(rows, 'dataset'), 'by_token_bucket': summarize(rows, 'token_bucket'),
              'load_average_after': os.getloadavg()}
    (HERE / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
