"""Independently recompute completed receiver microbenchmark diagnostics."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
reports = {}
for directory in sorted((ROOT / 'remote-evidence/gh200').glob('receiver-*-v3')):
    if not (directory / 'summary.json').exists():
        continue
    rows_file = directory / 'rows.jsonl'
    rows = [json.loads(line) for line in rows_file.read_text().splitlines()]
    summary = json.loads((directory / 'summary.json').read_text())
    grouped = defaultdict(list)
    no_compile = defaultdict(list)
    for row in rows:
        key = f"{row['method']}:{row['measurement']}"
        grouped[key].append(row['elapsed_ms'])
        assert row['elapsed_ms'] > 0
        assert row['finite_logits']
        assert row['token_exact'] == (row['top1_tokens'] == row['reference_top1_tokens'])
        delta = row['compile_counters_after']['unique_graphs'] - row['compile_counters_before']['unique_graphs']
        assert delta == row['new_compilations']
        assert bool(delta) == row['timed_row_triggered_compilation']
        if delta == 0:
            no_compile[key].append(row['elapsed_ms'])
    medians = {key: statistics.median(values) for key, values in grouped.items()}
    clean_medians = {key: statistics.median(values) for key, values in no_compile.items()}
    assert medians == summary['median_ms']
    assert clean_medians == summary['median_ms_without_new_compilation']
    assert len(rows) == 15 and all(len(values) == 5 for values in grouped.values())
    stable_rows = [row for row in rows if row['method'] == 'static_reuse']
    if stable_rows:
        assert len({row['cache_object_id'] for row in stable_rows}) == 1
        assert len({json.dumps(row['cache_storage_ptrs']) for row in stable_rows}) == 1
        assert all(row['static_object_stable'] and row['static_storage_stable'] for row in stable_rows)
    log = (directory.parent / (directory.name + '.log')).read_text()
    fallback = 'hit config.recompile_limit' in log or 'cache_size_limit' in log
    reports[directory.name] = {
        'rows_sha256': hashlib.sha256(rows_file.read_bytes()).hexdigest(),
        'rows': len(rows), 'prefix_tokens': sorted({row['prefix_tokens'] for row in rows}),
        'suffix_tokens': sorted({row['suffix_tokens'] for row in rows}),
        'median_ms': medians, 'all_top1_tokens_match': all(row['token_exact'] for row in rows),
        'timed_rows_with_compilation': sum(row['timed_row_triggered_compilation'] for row in rows),
        'fallback_warning': fallback,
        'qualified_compiled_steady_state': summary['mode'] == 'compile' and not fallback and all(row['new_compilations'] == 0 for row in rows),
        'max_abs_logit_difference': max(row['max_abs_logit_diff'] for row in rows),
    }
result = {
    'validation_passed': True,
    'limitations': [
        'One synthetic development prompt, five repeats, GH200; not held-out translation quality.',
        'Top-1 agreement only; BF16 logits differ and no full answer-generation gate was run.',
        'Suffix-only excludes fresh prefix preparation; do not equate this with full translation latency.',
        'Fresh-object compiled static run hit recompilation/fallback and is not a valid steady-state compiled result.',
    ],
    'runs': reports,
}
(ROOT / 'independent-receiver-v3-validation.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
