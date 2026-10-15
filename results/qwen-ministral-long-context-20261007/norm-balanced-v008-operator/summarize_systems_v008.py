"""Summarize preserved paired DEV systems measurements without changing gates."""
import datetime
import hashlib
import json
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
ATTEMPTS = {'control': HERE / 'status-20261014T161307794056Z',
            'treatment': HERE / 'status-20261014T163805270341Z'}


def interval(differences):
    rng = random.Random(20261016)
    values = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return [values[249], values[9749]]


def summarize(directory):
    raw = (directory / 'result/dev-rows.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    manifest = json.loads((directory / 'result/manifest.json').read_text())
    supervisor = json.loads((directory / 'supervisor-status.json').read_text())
    assert len(rows) == 48 and supervisor['stage'] == 'completed' and supervisor['returncode'] == 0
    report = {'evidence': str(directory), 'rows_sha256': hashlib.sha256(raw).hexdigest(),
              'placement': manifest['placement'], 'dtype': manifest['dtype'],
              'transport': manifest['transport'], 'peer_access_capable': manifest['peer_access_capable'],
              'devices': manifest['devices'], 'elapsed_seconds': supervisor['elapsed_seconds'],
              'peak_group_rss_bytes': supervisor['peak_group_rss_bytes'], 'budgets': {}}
    for budget in (16384, 32768):
        group = [r for r in rows if r['budget'] == budget]
        timed = [r for r in group if 'latency' in r]
        assert len(group) == 24 and len(timed) == 8
        assert [int(r['id'].split('-')[3]) for r in timed] == list(range(36, 44))
        per_case = []
        for row in timed:
            latency = row['latency']
            warm, native, source_inclusive = [latency[k] for k in
                ('warm_handoff_ms', 'native_receiver_ms', 'fresh_source_plus_warm_ms')]
            assert len(warm) == len(native) == len(source_inclusive) == 3
            assert all(abs(c-w-row['source_prefill_ms']) < 1e-6 for w, c in zip(warm, source_inclusive))
            per_case.append(dict(id=row['id'], warm_mean_ms=statistics.mean(warm),
                native_mean_ms=statistics.mean(native),
                derived_source_inclusive_mean_ms=statistics.mean(source_inclusive),
                source_prefill_ms=row['source_prefill_ms']))
        warm = [r['warm_mean_ms'] for r in per_case]
        native = [r['native_mean_ms'] for r in per_case]
        cold = [r['derived_source_inclusive_mean_ms'] for r in per_case]
        differences = [n-w for n, w in zip(native, warm)]
        report['budgets'][str(budget)] = dict(
            timing_case_count=8, repeats_per_case=3, timed_case_indices=[36, 43],
            warm_mean_ms=statistics.mean(warm), native_mean_ms=statistics.mean(native),
            derived_source_inclusive_mean_ms=statistics.mean(cold),
            warm_saving_mean_ms=statistics.mean(differences),
            warm_saving_paired_case_bootstrap_95pct_ms=interval(differences),
            warm_faster_cases=sum(w < n for w, n in zip(warm, native)),
            derived_source_inclusive_faster_cases=sum(c < n for c, n in zip(cold, native)),
            full_answer_case_count=len(group),
            full_answer_mean_ms={arm: statistics.mean(r['arms'][arm]['full_answer_ms'] for r in group)
                                 for arm in ('native', 'split-native', 'mapped', 'source')},
            mapped_warm_full_answer_mean_ms=statistics.mean(r['arms']['mapped']['warm_full_answer_ms'] for r in group),
            mapped_derived_source_inclusive_full_answer_mean_ms=statistics.mean(r['arms']['mapped']['fresh_source_full_answer_ms'] for r in group),
            source_positions_range=[min(r['source_positions'] for r in group), max(r['source_positions'] for r in group)],
            target_positions_range=[min(r['target_positions'] for r in group), max(r['target_positions'] for r in group)],
            peak_allocated_bytes=[max(r['peak_memory_allocated'][i] for r in group) for i in (0, 1)],
            peak_reserved_bytes=[max(r['peak_memory_reserved'][i] for r in group) for i in (0, 1)],
            per_case=per_case)
    return report


if __name__ == '__main__':
    report = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reports={label: summarize(path) for label, path in ATTEMPTS.items()},
        interpretation=['Warm first-token timing includes target tokenization/alignment, translation, local CUDA transfer, receiver suffix and cache cleanup.',
            'Source-inclusive times are derived by adding one observed source prefill to each warm repeat; they are not repeated cold end-to-end measurements.',
            'Three retained alternating-order repeats per case follow one discarded warmup; bootstrap resamples eight cases, not 24 repeats.',
            'Full-answer measurements include variable generated lengths and correctness; mapped full_answer_ms alone excludes translation/tokenization, which warm_full_answer_ms includes.',
            'Source baseline decodes its own captured/reconstructed augmented cache, not an independent full-prompt source prefill.',
            'Reported peaks are evaluation-case allocator peaks across all arms, not standalone serving memory or measured GPU utilization.',
            'Timing cannot establish scientific success when the independent quality/native integrity gates fail.'],
        campaign_complete=False, final_evaluated=False)
    path = HERE / 'paired-systems-v008.json'
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({label: {b: {k: v for k, v in row.items() if k != 'per_case'}
          for b, row in result['budgets'].items()} for label, result in report['reports'].items()}, indent=2))
