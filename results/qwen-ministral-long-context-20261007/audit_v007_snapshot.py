"""Audit paired training evidence against the immutable real-tokenizer preflight."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path

INITIAL_SHA = '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a'
PREFLIGHT_SHA = 'ee7c51537286e863702a90da2ceaf2f86347cccc4c198cae3a413aa4cf1bb4d6'


def audit(snapshot, preflight, arm, require_complete=False):
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    manifest = snapshot['files']['manifest.json']
    args = manifest['args']
    check(args['phase'] == 'train' and args['mode'] == 'joint', 'phase/mode plan mismatch')
    check(args['training_index_policy'] == 'per-budget' and args['natural_bundle'] is None, 'index/cohort plan mismatch')
    check(args['dev_cases'] == 12 and args['evaluate_every'] == 32 and args['evaluation_start_index'] == 0, 'monitoring plan mismatch')
    check(manifest['source_revision'] == 'b968826d9c46dd6066d109eabc6255188de91218', 'source revision mismatch')
    check(manifest['target_revision'] == '62fe147ff09274aafff903249ac86f3e6c827a85', 'target revision mismatch')
    check(snapshot['files']['failure.json'] is None, 'worker failure recorded')
    check(args['cache_supervision_policy'] == arm, 'arm mismatch')
    check(args['seed'] == 20261016 and args['steps'] == 128, 'seed/update plan mismatch')
    check(args['learning_rate'] == 3e-6 and args['calibration_cases'] == 188, 'optimizer/data plan mismatch')
    check(args['training_budgets'] == [16384, 32768], 'budget plan mismatch')
    check(manifest['loaded_checkpoint']['sha256'] == INITIAL_SHA, 'initial checkpoint mismatch')
    check(manifest['receiver_context_prefill_in_translated_arm'] is False, 'manifest permits prefill')
    frozen = [json.loads(row) for row in snapshot['frozen_model_audit_raw'].splitlines() if row]
    frozen_ok = len(frozen) == 2 and all(row['trainable_parameters'] == 0 and row['training'] is False for row in frozen)
    check(frozen_ok, 'both LMs must remain frozen')
    expected = {(row['budget'], row['index']): row for row in preflight['cases']}
    training = snapshot['training_rows']
    check(0 <= len(training) <= 128, 'invalid update count')
    case_hashes = []
    for index, row in enumerate(training):
        budget = (16384, 32768)[index % 2]
        reference = expected[budget, 188 + index // 2]
        check(row['step'] == index + 1 and row['budget'] == budget, f'update {index + 1} order')
        check(row['case_id'] == reference['id'] and row['case_hash'] == reference['case_hash'], f'update {index + 1} data')
        preflight_arm = 'uniform' if arm == 'uniform' else 'treatment'
        check(row['cache_supervision'] == reference[preflight_arm], f'update {index + 1} sampling')
        check(all(type(row[key]) in (int, float) and math.isfinite(row[key]) for key in ('loss', 'cache_loss', 'gradient_norm', 'ce', 'kl')), f'update {index + 1} nonfinite metrics')
        case_hashes.append(row['case_hash'])
    check(len(case_hashes) == len(set(case_hashes)), 'duplicate TRAIN case')
    traces, dev = 0, {}
    dev_ids = {}
    for budget in (2048, 16384, 32768):
        for index in range(12):
            task = ('lookup', 'composition', 'prose')[index % 3]
            namespace = f'kvx-v1:20261016:dev:b{budget}:i{index}:{task}'
            suffix = hashlib.sha256((namespace + '\0id').encode()).hexdigest()[:10].upper()
            dev_ids[f'dev-b{budget}-{task}-{index:05d}-{suffix}'] = (budget, task)
    for name, rows in snapshot.get('development_rows', {}).items():
        counts = {}
        check(len({row['id'] for row in rows}) == len(rows), name + ': duplicate monitoring case')
        for row in rows:
            mapped = row['arms']['mapped']
            expected_count = len(mapped['answer_ids']) + (0 if mapped['ended'] else 1)
            lengths = mapped['forward_lengths']
            check(row['split'] == 'dev', f'{name}: non-DEV case')
            check(dev_ids.get(row['id']) == (row['budget'], row['task']), f'{name}: monitoring identity mismatch')
            check(mapped['receiver_context_prefill'] is False, f"{name}:{row['id']} receiver prefill")
            check(len(lengths) == expected_count and lengths[0] == row['target_suffix_tokens'] and all(value == 1 for value in lengths[1:]), f"{name}:{row['id']} forward trace")
            key = str(row['budget'])
            count = counts.setdefault(key, dict(n=0, native=0, mapped=0))
            count['n'] += 1
            for label in ('native', 'mapped'):
                count[label] += int(row['arms'][label]['exact'])
            traces += 1
        dev[name] = counts
    supervisor = snapshot['supervisor']
    complete = supervisor['stage'] == 'completed' and supervisor.get('returncode') == 0 and snapshot['files']['status.json']['stage'] == 'complete'
    if require_complete:
        check(complete and len(training) == 128, 'training has not completed 128 updates')
        check(all(value is None for value in snapshot['processes'].values()), 'recorded worker/supervisor still present')
        check(len(snapshot['development_rows'].get('dev-step-00128-rows.jsonl', [])) == 36, 'endpoint monitoring panel incomplete')
        check({row['id'] for row in snapshot['development_rows'].get('dev-step-00128-rows.jsonl', [])} == set(dev_ids), 'endpoint monitoring identities incomplete')
    return dict(passed_integrity_checks=not failures, failures=failures, attempt=snapshot['attempt'], arm=arm,
                completed=complete, training_updates_verified=len(training), required_updates=128,
                counts_by_budget=dict(Counter(str(row['budget']) for row in training)), both_models_frozen=frozen_ok,
                mapped_no_receiver_context_prefill_traces_verified=traces, monitoring_development=dev,
                fixed_endpoint_evaluated=False, development_only=True, final_outcomes_seen=False,
                scientific_success=False, full_campaign_complete=False, placement=manifest['placement'],
                transport=manifest['transport'], dtype=manifest['dtype'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=('uniform', 'fact-mixed'))
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    raw = (here / 'transfer-v007-lily-cpu-preflight.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PREFLIGHT_SHA
    snapshot_raw = args.snapshot.read_bytes()
    result = audit(json.loads(snapshot_raw), json.loads(raw), args.arm, args.require_complete)
    now = datetime.datetime.now(datetime.timezone.utc)
    result.update(audited_at=now.isoformat(), snapshot=args.snapshot.name,
                  snapshot_sha256=hashlib.sha256(snapshot_raw).hexdigest(), preflight_sha256=PREFLIGHT_SHA)
    path = here / f"v007-{args.arm}-{'completion' if args.require_complete else 'progress'}-audit-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(dict(audit=path.name, passed=result['passed_integrity_checks'], failures=result['failures'], updates=result['training_updates_verified'])))
    if not result['passed_integrity_checks']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
