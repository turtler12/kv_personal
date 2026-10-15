"""Offline completion/integrity audit of the fixed-step paired v007 DEV experiment.

Inputs are four full collector snapshots. Completion additionally requires exact
raw_files (manifest.json and training.jsonl/dev-rows.jsonl), launch-receipt.json,
and the training step-00128.json receipt. `passed` never means scientific success.
No model is loaded and no remote operation or final-data evaluation is performed.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

from audit_results import correct, finite_real, paired_interval, token_ids, wilson
from audit_v007_snapshot import INITIAL_SHA, PREFLIGHT_SHA, audit as audit_training

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    'paired_diagnostic_bindings', HERE / 'native-reconstruction-diagnostic-v001/bindings.py')
_bound = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bound)
SOURCE_FILES = _bound.SOURCE_FILES
ROOT = _bound.ROOT
BUDGETS = (16384, 32768)
TASKS = ('lookup', 'composition', 'prose')
ARMS = ('uniform', 'fact-mixed')
CONTROLS = {'native', 'split-native', 'mapped', 'zero', 'wrong-source', 'no-context', 'source'}
EXPECTED = {_bound.expected_case_id('dev', b, i): (b, TASKS[i % 3])
            for b in BUDGETS for i in range(12, 36)}
TIMED = {_bound.expected_case_id('dev', b, i) for b in BUDGETS for i in range(12, 20)}


def sha(raw):
    return hashlib.sha256(raw.encode() if isinstance(raw, str) else raw).hexdigest()


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _check(failures, condition, message):
    if not condition:
        failures.append(message)


def _reject_nonfinite_json(value):
    raise ValueError('nonfinite JSON number: ' + value)


def _raw_binding(snapshot, filename, parsed, failures, *, jsonl=False):
    raw = snapshot.get('raw_files', {}).get(filename)
    if not isinstance(raw, str):
        failures.append('missing exact raw artifact: ' + filename)
        return None
    try:
        decoded = ([json.loads(line, parse_constant=_reject_nonfinite_json) for line in raw.splitlines() if line.strip()]
                   if jsonl else json.loads(raw, parse_constant=_reject_nonfinite_json))
        _check(failures, decoded == parsed, 'raw/parsed artifact mismatch: ' + filename)
    except (TypeError, ValueError):
        failures.append('invalid raw artifact: ' + filename)
    return sha(raw)


def _common(snapshot, phase, arm, failures):
    files = snapshot['files']
    manifest = files['manifest.json']
    supervisor = snapshot.get('supervisor') or {}
    attempt = snapshot.get('attempt', '')
    _check(failures, isinstance(attempt, str) and Path(attempt).name == attempt and
           attempt.startswith(f'{phase}-v007-lily-{arm}-'), 'attempt arm/version mismatch')
    _check(failures, supervisor.get('stage') == 'completed' and
           type(supervisor.get('returncode')) is int and supervisor['returncode'] == 0 and
           (files.get('status.json') or {}).get('stage') == 'complete', 'attempt has not completed')
    processes = snapshot.get('processes', {})
    pids = [supervisor.get('supervisor_pid'), supervisor.get('child_pid')]
    _check(failures, all(type(pid) is int and str(pid) in processes and processes[str(pid)] is None
                         for pid in pids), 'worker/supervisor exit evidence missing')
    _check(failures, 'failure.json' in files and files['failure.json'] is None, 'worker failure recorded or evidence missing')
    _check(failures, not snapshot.get('natural_rows') and not snapshot.get('rows'), 'unexpected nonpaired outcomes')
    _check(failures, manifest.get('receiver_context_prefill_in_translated_arm') is False,
           'manifest permits receiver prefill')
    _check(failures, manifest.get('source_revision') == 'b968826d9c46dd6066d109eabc6255188de91218' and
           manifest.get('target_revision') == '62fe147ff09274aafff903249ac86f3e6c827a85', 'model revision mismatch')
    frozen = [json.loads(line) for line in (snapshot.get('frozen_model_audit_raw') or '').splitlines() if line.strip()]
    frozen_ok = (len(frozen) == 2 and {row.get('device') for row in frozen} == {'cuda:0', 'cuda:1'} and
                 all(row.get('training') is False and type(row.get('trainable_parameters')) is int and
                     row['trainable_parameters'] == 0 for row in frozen))
    _check(failures, frozen_ok, 'both LMs must remain frozen')
    launch = files.get('launch-receipt.json') or {}
    _check(failures, launch.get('stage') == 'supervisor-started' and launch.get('attempt') == attempt and
           launch.get('files') == SOURCE_FILES,
           'immutable source launch receipt missing or changed')
    launch_sha = _raw_binding(snapshot, 'launch-receipt.json', launch, failures)
    manifest_sha = _raw_binding(snapshot, 'manifest.json', manifest, failures)
    args = manifest['args']
    _check(failures, args.get('root') == ROOT and args.get('output') == f'{ROOT}/runs/{attempt}/result',
           'manifest attempt path mismatch')
    _check(failures, manifest.get('loaded_checkpoint', {}).get('saved_mode') == 'joint',
           'checkpoint mode must be joint')
    return dict(manifest_sha256=manifest_sha, launch_receipt_sha256=launch_sha, both_lms_frozen=frozen_ok)


def _evaluation(snapshot, training, arm, failures):
    manifest = snapshot['files']['manifest.json']
    args = manifest['args']
    expected_args = dict(phase='evaluate', mode='joint', split='dev', cases=24,
                         evaluation_start_index=12, budgets=list(BUDGETS), seed=20261016,
                         natural_bundle=None)
    _check(failures, all(args.get(k) == v for k, v in expected_args.items()), 'fresh DEV evaluation plan mismatch')
    endpoint = training['files'].get('step-00128.json') or {}
    checkpoint = manifest.get('loaded_checkpoint') or {}
    endpoint_sha = endpoint.get('sha256')
    _check(failures, endpoint.get('name') == 'step-00128.pt' and
           (endpoint.get('metadata') or {}).get('step') == 128 and is_sha(endpoint_sha),
           'fixed step128 checkpoint receipt missing or invalid')
    endpoint_receipt_sha = _raw_binding(training, 'step-00128.json', endpoint, failures)
    _check(failures, args.get('checkpoint') == f"{ROOT}/runs/{training['attempt']}/result/step-00128.pt" and
           checkpoint.get('sha256') == endpoint_sha and checkpoint.get('saved_mode') == 'joint' and
           (checkpoint.get('metadata') or {}).get('step') == 128,
           'evaluation must load this arm fixed step128 endpoint, never best.pt')
    train_manifest = training['files']['manifest.json']
    for field in ('mapper_geometry', 'source_config', 'target_config', 'source_front', 'source_back',
                  'target_front', 'target_back', 'placement', 'dtype', 'transport'):
        _check(failures, field in manifest and manifest[field] == train_manifest.get(field),
               'training/evaluation provenance mismatch: ' + field)
    rows = snapshot.get('diagnostic_rows', [])
    cases = snapshot.get('diagnostic_cases', [])
    ids = [r['id'] for r in rows]
    _check(failures, len(rows) == 48 and len(set(ids)) == 48 and set(ids) == set(EXPECTED),
           'evaluation requires exactly 48 unique fresh DEV IDs12–35')
    _check(failures, len(cases) == 48 and {c['id'] for c in cases} == set(EXPECTED),
           'full evaluation cases missing or duplicated')
    by_id = {c['id']: c for c in cases}
    _check(failures, {r['id'] for r in rows if 'latency' in r} == TIMED and
           sum('latency' in r for r in rows) == 16, 'timings require exactly 16 rows at indices12–19')
    reconstruction_failures = []
    reconstruction_checks = []
    quality = {}
    latency = {}
    for row in rows:
        identity = row['id']
        label = identity + ': '
        _check(failures, row.get('split') == 'dev' and EXPECTED.get(identity) == (row.get('budget'), row.get('task')),
               label + 'DEV identity/budget/task mismatch')
        case = by_id.get(identity, {})
        _check(failures, bool(case) and row.get('case_hash') == _bound.digest(case) and
               case.get('split') == 'dev' and (case.get('budget'), case.get('task')) == EXPECTED.get(identity),
               label + 'case content/hash mismatch')
        suffix = row.get('target_suffix_tokens')
        positions = row.get('target_positions')
        outputs = row.get('arms', {})
        if set(outputs) != CONTROLS:
            failures.append(label + 'all seven controls required')
            continue
        for control, output in outputs.items():
            _check(failures, isinstance(output.get('answer'), str) and isinstance(output.get('expected'), str),
                   label + control + ' answer evidence missing')
            expected = case.get('wrong_answer' if control == 'wrong-source' else 'answer')
            _check(failures, output.get('expected') == expected, label + control + ' expected answer mismatch')
            _check(failures, type(output.get('exact')) is bool and output['exact'] == correct(output, False),
                   label + control + ' recorded score disagrees with answer')
            ids_out = output.get('answer_ids')
            eos = 151645 if control == 'source' else 2
            valid_ids = token_ids(ids_out)
            _check(failures, valid_ids and type(output.get('ended')) is bool and
                   output['ended'] == (ids_out[-1] == eos) and eos not in ids_out[:-1],
                   label + control + ' token/EOS evidence inconsistent')
            lengths = output.get('forward_lengths')
            _check(failures, isinstance(lengths, list) and bool(lengths) and
                   all(type(v) is int and v > 0 for v in lengths) and valid_ids and
                   len(lengths) == len(ids_out) + (0 if output.get('ended') else 1) and
                   all(v == 1 for v in lengths[1:]), label + control + ' forward trace invalid')
            if control != 'source':
                first_length = (positions + suffix if control == 'native' else
                                len(manifest['target_front']) + suffix if control == 'no-context' else suffix)
                _check(failures, isinstance(lengths, list) and bool(lengths) and lengths[0] == first_length,
                       label + control + ' first forward length mismatch')
            _check(failures, finite_real(output.get('full_answer_ms')) and output['full_answer_ms'] > 0,
                   label + control + ' full-answer latency missing or invalid')
        _check(failures, case.get('wrong_answer') != case.get('answer'), label + 'counterfactual answer unchanged')
        suffix = row.get('target_suffix_tokens')
        positions = row.get('target_positions')
        mapped = outputs['mapped']
        _check(failures, type(suffix) is int and suffix > 0 and
               mapped.get('forward_lengths', [None])[0] == suffix and
               mapped.get('receiver_context_prefill') is False, label + 'mapped suffix-only trace invalid')
        _check(failures, type(positions) is int and positions > 8192 and type(suffix) is int and
               positions + suffix + len(mapped['answer_ids']) <= row['budget'], label + 'long context budget invalid')
        timing_values = [row.get(k) for k in ('tokenization_ms', 'translation_ms', 'source_prefill_ms')]
        full_values = [mapped.get(k) for k in ('full_answer_ms', 'warm_full_answer_ms', 'fresh_source_full_answer_ms')]
        timing_valid = all(finite_real(v) and v > 0 for v in timing_values + full_values)
        _check(failures, timing_valid, label + 'full-answer timing components missing or invalid')
        if timing_valid:
            tokenization, translation, source = timing_values
            full, warm, fresh = full_values
            _check(failures, math.isclose(warm, tokenization + translation + full, rel_tol=1e-9, abs_tol=1e-6) and
                   math.isclose(fresh, warm + source, rel_tol=1e-9, abs_tol=1e-6),
                   label + 'derived full-answer timing arithmetic mismatch')
        for field in ('peak_memory_allocated', 'peak_memory_reserved'):
            values = row.get(field)
            _check(failures, isinstance(values, list) and len(values) == 2 and
                   all(type(v) is int and v >= 0 for v in values), label + field + ' evidence invalid')
        direct, split = outputs['native'], outputs['split-native']
        cosine, maximum = split.get('native_first_cosine'), split.get('native_first_max_abs')
        reconstruction = dict(id=identity, budget=row['budget'],
            greedy_ids_equal=token_ids(direct.get('answer_ids')) and direct['answer_ids'] == split.get('answer_ids'),
            both_ended=direct.get('ended') is True and split.get('ended') is True,
            cosine=cosine if finite_real(cosine) else None,
            maximum_absolute_error=maximum if finite_real(maximum) else None,
            cosine_passed=finite_real(cosine) and cosine >= .999,
            maximum_absolute_error_passed=finite_real(maximum) and 0 <= maximum <= .5)
        reconstruction_checks.append(reconstruction)
        reconstruction_ok = all(reconstruction[key] for key in
                                ('greedy_ids_equal', 'both_ended', 'cosine_passed', 'maximum_absolute_error_passed'))
        _check(reconstruction_failures, reconstruction_ok, label + 'original native reconstruction gate failed')
    for budget in BUDGETS:
        selected = [r for r in rows if r.get('budget') == budget and set(r.get('arms', {})) == CONTROLS]
        quality[str(budget)] = {
            control: dict(correct=sum(correct(r['arms'][control], False) for r in selected), count=len(selected),
                          accuracy=mean(correct(r['arms'][control], False) for r in selected) if selected else None,
                          terminated=sum(r['arms'][control].get('ended') is True for r in selected),
                          wilson_95=wilson(sum(correct(r['arms'][control], False) for r in selected), len(selected)),
                          by_task={task: sum(correct(r['arms'][control], False) for r in selected if r['task'] == task)
                                   for task in TASKS})
            for control in sorted(CONTROLS)}
        timed = [r for r in selected if 'latency' in r]
        retained = []
        for row in timed:
            values = row['latency']
            series = [values.get(k) for k in ('warm_handoff_ms', 'native_receiver_ms', 'fresh_source_plus_warm_ms')]
            valid = (all(isinstance(s, list) and len(s) == 3 and all(finite_real(v) and v > 0 for v in s)
                         for s in series) and all(c >= w for c, w in zip(series[2], series[0])))
            _check(failures, valid, row['id'] + ': invalid three-repeat paired latency')
            _check(failures, values.get('warm_includes_tokenization') is True and
                   values.get('cache_cleanup_included') is True, row['id'] + ': latency boundary evidence missing')
            if valid:
                source = row.get('source_prefill_ms')
                _check(failures, finite_real(source) and all(
                    math.isclose(c, w + source, rel_tol=1e-9, abs_tol=1e-6) for c, w in zip(series[2], series[0])),
                    row['id'] + ': derived source-inclusive first-token timing arithmetic mismatch')
                retained.append(tuple(mean(s) for s in series))
        if retained:
            warm, native, cold = map(list, zip(*retained))
            latency[str(budget)] = dict(count=len(retained), warm_handoff_mean_ms=mean(warm),
                native_receiver_mean_ms=mean(native), warm_speedup=mean(native) / mean(warm),
                warm_faster_than_native=mean(warm) < mean(native),
                paired_savings_95_ms=paired_interval([n - w for w, n in zip(warm, native)]),
                source_inclusive_derived_mean_ms=mean(cold), cold_faster_than_native=mean(cold) < mean(native))
        else:
            latency[str(budget)] = dict(count=0)
        def finite_mean(values):
            return mean(values) if values and all(finite_real(v) for v in values) else None
        latency[str(budget)]['full_answer'] = dict(
            count=len(selected),
            native_mean_ms=finite_mean([r['arms']['native'].get('full_answer_ms') for r in selected]),
            mapped_warm_mean_ms=finite_mean([r['arms']['mapped'].get('warm_full_answer_ms') for r in selected]),
            mapped_source_inclusive_derived_mean_ms=finite_mean([r['arms']['mapped'].get('fresh_source_full_answer_ms') for r in selected]))
        latency[str(budget)]['components'] = {key: finite_mean([r.get(key) for r in selected])
                                           for key in ('tokenization_ms', 'translation_ms', 'source_prefill_ms')}
        latency[str(budget)]['peak_memory_bytes'] = {
            key: [max(r[key][device] for r in selected) for device in range(2)]
            for key in ('peak_memory_allocated', 'peak_memory_reserved')
            if selected and all(isinstance(r.get(key), list) and len(r[key]) == 2 and
                                all(type(v) is int and v >= 0 for v in r[key]) for r in selected)}
    return dict(fixed_endpoint_sha256=endpoint_sha, endpoint_receipt_sha256=endpoint_receipt_sha,
                evaluation_rows_sha256=_raw_binding(snapshot, 'dev-rows.jsonl', rows, failures, jsonl=True),
                evaluation_rows_verified=len(rows), quality=quality, latency=latency,
                placement=manifest['placement'], dtype=manifest['dtype'], transport=manifest['transport'],
                latency_scope='DEV; paired first-token timings and separate full-answer timings',
                source_arm='Qwen augmented reconstructed source cache; not independently measured full-prompt Qwen',
                reconstruction=dict(passed=len(rows) == 48 and not reconstruction_failures and
                                    all(set(r.get('arms', {})) == CONTROLS for r in rows),
                                    count=len(reconstruction_checks), failures=reconstruction_failures,
                                    cases=reconstruction_checks,
                                    criteria=dict(greedy_ids_equal=True, eos_required=True,
                                                  minimum_cosine=.999, maximum_absolute_error=.5)))


def audit(uniform_training, fact_training, uniform_evaluation, fact_evaluation, preflight):
    """Return a fail-closed, diagnostic-compatible completion receipt and DEV results."""
    failures, arms = [], {}
    inputs = dict(zip(ARMS, ((uniform_training, uniform_evaluation), (fact_training, fact_evaluation))))
    for arm, (training, evaluation) in inputs.items():
        local = []
        entry = dict(training_attempt=training.get('attempt'), evaluation_attempt=evaluation.get('attempt'))
        try:
            train_common = _common(training, 'train', arm, local)
            eval_common = _common(evaluation, 'evaluate', arm, local)
            train = audit_training(training, preflight, arm, require_complete=True)
            local.extend(train['failures'])
            entry.update(training_manifest_sha256=train_common['manifest_sha256'],
                         evaluation_manifest_sha256=eval_common['manifest_sha256'],
                         training_launch_receipt_sha256=train_common['launch_receipt_sha256'],
                         evaluation_launch_receipt_sha256=eval_common['launch_receipt_sha256'],
                         both_lms_frozen=train_common['both_lms_frozen'] and eval_common['both_lms_frozen'],
                         training_updates_verified=train['training_updates_verified'],
                         training_rows_sha256=_raw_binding(training, 'training.jsonl', training['training_rows'], local, jsonl=True))
            entry.update(_evaluation(evaluation, training, arm, local))
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
            local.append(f'malformed/incomplete snapshot evidence: {type(exc).__name__}: {exc}')
        entry['failures'] = local
        arms[arm] = entry
        failures.extend(f'{arm}: {failure}' for failure in local)
    try:
        _check(failures, uniform_training['files']['manifest.json']['loaded_checkpoint']['sha256'] ==
               fact_training['files']['manifest.json']['loaded_checkpoint']['sha256'] == INITIAL_SHA,
               'paired training must share the preregistered initial checkpoint')
        def identity(snapshot):
            return [(r['case_id'], r['budget'], r['case_hash']) for r in snapshot['training_rows']]
        _check(failures, identity(uniform_training) == identity(fact_training), 'paired training cases differ')
        def evaluation_identity(snapshot):
            return {r['id']: r['case_hash'] for r in snapshot['diagnostic_rows']}
        _check(failures, evaluation_identity(uniform_evaluation) == evaluation_identity(fact_evaluation),
               'paired evaluation cases differ')
    except (KeyError, TypeError):
        failures.append('paired provenance evidence missing')
    comparisons = {}
    for budget in BUDGETS:
        u = {r.get('id'): r for r in uniform_evaluation.get('diagnostic_rows', []) if r.get('budget') == budget}
        f = {r.get('id'): r for r in fact_evaluation.get('diagnostic_rows', []) if r.get('budget') == budget}
        pairs = [(u[i], f[i]) for i in sorted(u.keys() & f.keys())
                 if all('mapped' in r.get('arms', {}) for r in (u[i], f[i]))]
        try:
            differences = [int(correct(b['arms']['mapped'], False)) - int(correct(a['arms']['mapped'], False)) for a, b in pairs]
            by_task = {task: sum(d for (a, _), d in zip(pairs, differences) if a.get('task') == task) for task in TASKS}
            comparisons[str(budget)] = dict(paired_cases=len(pairs), exact_gain=sum(differences),
                accuracy_gain=mean(differences) if differences else None, paired_difference_95=paired_interval(differences),
                gain_by_task=by_task, meets_preregistered_counts=len(pairs) == 24 and sum(differences) >= 2 and
                by_task['composition'] >= 1 and by_task['lookup'] >= 0 and by_task['prose'] >= 0)
        except (KeyError, TypeError, ValueError, AttributeError):
            failures.append(f'{budget}: malformed paired quality evidence')
    complete = not failures
    reconstruction_passed = all(arms[a].get('reconstruction', {}).get('passed') is True for a in ARMS)
    native_passed = all(arms[a].get('quality', {}).get(str(b), {}).get('native', {}).get('accuracy', 0) is not None and
                        arms[a].get('quality', {}).get(str(b), {}).get('native', {}).get('accuracy', 0) >= .95
                        for a in ARMS for b in BUDGETS)
    interpretable = complete and reconstruction_passed and native_passed
    counts_passed = len(comparisons) == 2 and all(v['meets_preregistered_counts'] for v in comparisons.values())
    return dict(passed=complete, passed_meaning='Verified paired completion and evidence integrity, not scientific success.',
                failures=failures, source_files=SOURCE_FILES, initial_checkpoint_sha256=INITIAL_SHA,
                preflight_sha256=PREFLIGHT_SHA, arms=arms, paired_quality=comparisons,
                native_prerequisites_passed=native_passed, original_reconstruction_passed=reconstruction_passed,
                treatment_advance=dict(preregistered_counts_passed=counts_passed, interpretable=interpretable,
                                       advance=interpretable and counts_passed),
                development_only=True, final_outcomes_seen=False, scientific_success=False, full_campaign_complete=False,
                limitations=['DEV selection only; original final gates remain unchanged.',
                             'Paired intervals bootstrap cases; 24 cases per budget do not establish final success.',
                             'Source-inclusive latency adds one source-prefill measurement to warm repeats; it is not repeated cold end-to-end timing.',
                             'Checkpoint bytes are bound by collected step128 receipts and must be independently rehashed by the diagnostic launcher.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('uniform-training', 'fact-training', 'uniform-evaluation', 'fact-evaluation'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    preflight_raw = (HERE / 'transfer-v007-lily-cpu-preflight.json').read_bytes()
    if sha(preflight_raw) != PREFLIGHT_SHA:
        parser.error('immutable preflight SHA256 mismatch')
    paths = [args.uniform_training, args.fact_training, args.uniform_evaluation, args.fact_evaluation]
    raw = [path.read_bytes() for path in paths]
    result = audit(*(json.loads(value) for value in raw), json.loads(preflight_raw))
    result.update(audited_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  snapshots=[dict(path=str(path), sha256=sha(value)) for path, value in zip(paths, raw)])
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(args.output), passed=result['passed'], failures=result['failures'],
                          treatment_advance=result['treatment_advance'])))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
