"""Recompute the predeclared scale-development screen; never certify a route."""
import collections
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'mps-qwen-phi-train-scale-v1-memory1'


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {row['case_id']: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f'duplicate case ID in {path}')
    return indexed


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    hypothesis = json.loads((ROOT / 'iteration-scale-v1-hypothesis.json').read_text())
    rule = hypothesis['development_promotion_screen']
    schedule = hypothesis['schedule']
    baseline = read_rows(RUN / 'dev-step-00000.jsonl')
    natural_ids = {key for key, row in baseline.items() if row['category'] == 'natural'}
    exact_ids = set(baseline) - natural_ids
    if len(natural_ids) != 256 or len(exact_ids) != 128:
        raise ValueError('baseline does not cover the frozen384-case development set')
    base_regressions = sum(baseline[k]['native_correct'] and not baseline[k]['mapped_correct'] for k in exact_ids)
    base_delta = sum(baseline[k]['nll_delta'] for k in sorted(natural_ids)) / len(natural_ids)
    thresholds = {
        'native_regressions_maximum': math.floor(base_regressions * rule['native_regressions_maximum_fraction_of_reference']),
        'mean_nll_delta_maximum': base_delta * rule['mean_nll_delta_maximum_fraction_of_reference'],
        'natural_documents_improved_minimum': rule['natural_documents_improved_minimum'],
    }
    evaluations = []
    for summary_path in sorted(RUN.glob('dev-step-*-summary.json')):
        step = int(summary_path.name.split('-')[2])
        if step < 0 or step > schedule['steps'] or step % schedule['evaluate_every']:
            raise ValueError('unexpected evaluation step')
        rows = read_rows(RUN / f'dev-step-{step:05d}.jsonl')
        if set(rows) != set(baseline) or any(rows[k]['category'] != baseline[k]['category'] for k in rows):
            raise ValueError('development case identity/category set changed')
        summary = json.loads(summary_path.read_text())
        exact = [rows[k] for k in sorted(exact_ids)]
        natural = [rows[k] for k in sorted(natural_ids)]
        regressions = sum(row['native_correct'] and not row['mapped_correct'] for row in exact)
        mapped_correct = sum(row['mapped_correct'] for row in exact)
        native_correct = sum(row['native_correct'] for row in exact)
        for row in natural:
            if row['mapped']['scored_tokens'] != 64 or row['native']['scored_tokens'] != 64:
                raise ValueError('natural row must score64tokens')
            measured_delta = row['mapped']['nll'] - row['native']['nll']
            if not math.isfinite(measured_delta) or abs(measured_delta - row['nll_delta']) > 1e-10:
                raise ValueError('natural NLL delta is invalid')
        delta = sum(row['nll_delta'] for row in natural) / len(natural)
        if (summary['native_regressions'], summary['mapped_correct'], summary['native_correct']) != (regressions, mapped_correct, native_correct):
            raise ValueError('summary disagrees with exact evidence rows')
        if abs(summary['mean_nll_delta'] - delta) > 1e-10:
            raise ValueError('summary disagrees with natural evidence rows')
        calls = [call for row in rows.values() for call in row['mapped']['forward_trace']]
        if not calls or any(call['used_native_prefix'] or call['prefix_tokens_forwarded'] != 0 for call in calls):
            raise ValueError('mapped receiver forwarded prefix tokens')
        improved = sum(rows[k]['nll_delta'] < baseline[k]['nll_delta'] for k in natural_ids)
        conditions = {
            'native_regressions': regressions <= thresholds['native_regressions_maximum'],
            'natural_mean_nll': delta <= thresholds['mean_nll_delta_maximum'],
            'natural_documents_improved': improved >= thresholds['natural_documents_improved_minimum'],
        }
        checkpoint = RUN / ('initial.pt' if step == 0 else f'step-{step:05d}.pt')
        evaluations.append({
            'step': step, 'quality_certified': False, 'mapped_correct': mapped_correct,
            'native_correct': native_correct, 'native_regressions': regressions,
            'mean_nll_delta': delta, 'natural_documents_improved': improved,
            'conditions': conditions, 'joint_development_screen_passed': all(conditions.values()),
            'exact_mapped_response_histogram': dict(collections.Counter(row['mapped']['response'] for row in exact)),
            'mapped_forward_calls': len(calls), 'mapped_prefix_tokens_forwarded': 0,
            'checkpoint_sha256': sha(checkpoint), 'rows_sha256': sha(RUN / f'dev-step-{step:05d}.jsonl'),
        })
    selected = min(evaluations, key=lambda x: (x['native_regressions'], x['mean_nll_delta'], -x['mapped_correct'], x['step']))
    complete = (RUN / 'DONE.json').exists()
    if complete and evaluations[-1]['step'] != schedule['steps']:
        raise ValueError('DONE lacks final scheduled evaluation')
    result = {
        'quality_certified': False, 'scope': 'development screen only', 'run_complete': complete,
        'hypothesis_sha256': sha(ROOT / 'iteration-scale-v1-hypothesis.json'),
        'evaluator_sha256': sha(Path(__file__)), 'thresholds': thresholds,
        'evaluations': evaluations, 'selected_step_from_completed_evaluations': selected['step'],
        'selected_joint_development_screen_passed': selected['joint_development_screen_passed'],
        'decision': ('inspect diagnostic evidence for next bounded hypothesis' if complete and not selected['joint_development_screen_passed'] else 'continue current schedule' if not complete else 'prepare independent protocol-v2 qualification; not yet certified'),
    }
    output = ROOT / 'scale-memory1-screen-progress.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
