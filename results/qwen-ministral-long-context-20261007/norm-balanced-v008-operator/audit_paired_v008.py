"""Bounded offline v008 DEV audit. No latency analysis, models or remote actions.

Numerical native integrity uses recorded raw metrics unless actual vectors are
separately audited. Completion/integrity and development advancement are separate.
"""
import argparse
import ast
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
sys.path.insert(0, str(CAMPAIGN))
from audit_results import correct, finite_real, token_ids, normalize
from audit_v007_paired_evaluation import _bound

BUDGETS = (16384, 32768)
TASKS = ('lookup', 'composition', 'prose')
ARMS = ('native', 'split-native', 'mapped', 'wrong-source', 'zero', 'no-context', 'source')
EXPECTED = {_bound.expected_case_id('dev', b, i): (b, TASKS[i % 3])
            for b in BUDGETS for i in range(36, 60)}
PLAN_SHA = '86f04fd07106496cc2b52aff4460462ea248404c4f395d3bc2fb9171afa11dc4'
DESIGN_SHA = '60efdb04b2bd3bc94ed0b3472323a1c410c5c996df25eb9aa689fe84aa5cd0f9'
CHECKPOINTS = dict(control='59a7a4039c3bb0de096c5dadbc29766a151230d6ea714977ff4963c078474026',
                   treatment='6e85e41090a739e9159131b99bb0ffee66bc84b4852b7b7042e9e481f0ba9610')
INITIAL_SHA = '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a'
CORE_HASHES = {'modeling.py': '2ed695dd932ba244f2c7253c54b40c6598cc3f38fd4c722edec64f1024862905',
               'experiment.py': '233a6e4f896c9f01e5ea78044fe3a79c680b9329eaa1a2122d699449233c4514'}


def implementation_evidence(launch, failures):
    package = read(HERE / 'package-receipt.json')
    check(failures, launch['deployment_sha256'] == package['deployment_sha256'], 'deployment package differs')
    core = CAMPAIGN / 'norm-balanced-candidate-v008'
    verified = all(sha(core / n) == value == package['manifest']['files']['core/' + n]
                   for n, value in CORE_HASHES.items())
    check(failures, verified, 'frozen/evaluation implementation hash differs')
    source = ast.parse((core / 'experiment.py').read_text())
    original = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'normalized_answer')
    helper = ast.parse(inspect.getsource(normalize)).body[0]
    # The frozen functions differ only in their argument name, not scoring logic.
    class ArgumentName(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id='argument' if node.id in ('value', 'text') else node.id, ctx=node.ctx), node)
    original_body = ast.dump(ArgumentName().visit(ast.Module(body=original.body, type_ignores=[])), include_attributes=False)
    helper_body = ast.dump(ArgumentName().visit(ast.Module(body=helper.body, type_ignores=[])), include_attributes=False)
    check(failures, original_body == helper_body, 'rescorer differs from deployed normalized_answer')
    return dict(deployed_code_hashes_verified=verified, source_sha256=CORE_HASHES,
                scoring_ast_equivalent=original_body == helper_body,
                frozen_evaluation_basis='FrozenLM.__init__ calls eval()/requires_grad_(False); evaluate_case uses torch.no_grad(); evaluate phase has no optimizer call.',
                fresh_evaluation_tensor_hash_or_gradient_receipts=False,
                actual_cache_position_vectors_retained=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError('nonfinite JSON: ' + value)
    return json.loads(Path(path).read_text(), parse_constant=reject)


def read_lines(path):
    return [json.loads(line, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
            for line in Path(path).read_text().splitlines() if line.strip()]


def check(failures, condition, label):
    if not condition:
        failures.append(label)


def load_evidence(directory):
    root = Path(directory)
    names = ['launch-receipt.json', 'worker-receipt.json', 'supervisor-status.json',
             'result/status.json', 'result/manifest.json', 'result/dev-summary.json',
             'result/dev-cases.jsonl', 'result/dev-rows.jsonl']
    data = {n: read_lines(root / n) if n.endswith('.jsonl') else read(root / n) for n in names}
    data['hashes'] = {n: sha(root / n) for n in names}
    data['directory'] = str(root)
    frozen_path = root / 'frozen-model-audit.jsonl'
    data['frozen'] = read_lines(frozen_path) if frozen_path.exists() else []
    if frozen_path.exists():
        data['hashes']['frozen-model-audit.jsonl'] = sha(frozen_path)
    return data


def audit_arm(data, label):
    failures, reconstruction, per_case = [], [], []
    launch, worker, supervisor = [data[n] for n in ('launch-receipt.json', 'worker-receipt.json', 'supervisor-status.json')]
    manifest = data['result/manifest.json']
    rows, cases = data['result/dev-rows.jsonl'], data['result/dev-cases.jsonl']
    args = manifest['args']
    operation = 'evaluate_' + label
    implementation = implementation_evidence(launch, failures)
    check(failures, supervisor.get('stage') == 'completed' and supervisor.get('returncode') == 0
          and data['result/status.json'].get('stage') == 'complete' and worker.get('status') == 'complete', 'incomplete execution')
    check(failures, launch.get('operation') == worker.get('stage') == operation, 'operation mismatch')
    check(failures, launch.get('prerequisites') == worker.get('prerequisites'), 'worker/launch prerequisites differ')
    for field in ('deployment_sha256', 'operator_sha256'):
        check(failures, launch.get(field) == worker.get(field) and len(launch.get(field, '')) == 64, field + ' receipt mismatch')
    checkpoint = manifest['loaded_checkpoint']
    prerequisites = worker['prerequisites']
    check(failures, checkpoint.get('sha256') == prerequisites.get('checkpoint_sha256') == CHECKPOINTS[label]
          and args.get('checkpoint') == prerequisites.get('checkpoint')
          and Path(args.get('checkpoint', '')).name == 'step-00128.pt'
          and checkpoint.get('saved_mode') == 'joint' and checkpoint.get('metadata', {}).get('step') == 128,
          'fixed step128 provenance mismatch')
    expected_args = dict(phase='evaluate', split='dev', cases=24, evaluation_start_index=36,
                         budgets=list(BUDGETS), seed=20261016, mode='joint', rank=64, chunk_size=512, natural_bundle=None)
    check(failures, all(args.get(k) == v for k, v in expected_args.items()), 'evaluation plan differs')
    check(failures, manifest.get('placement') == dict(source='cuda:0', translator='cuda:0', receiver='cuda:1')
          and manifest.get('visible_devices') == '0,1'
          and manifest.get('dtype') == dict(language_models='bfloat16', mapper='float32', transferred_kv='bfloat16'), 'placement/dtype differs')
    check(failures, manifest.get('receiver_context_prefill_in_translated_arm') is False, 'manifest permits receiver prefill')
    check(failures, manifest.get('source_revision') == 'b968826d9c46dd6066d109eabc6255188de91218'
          and manifest.get('target_revision') == '62fe147ff09274aafff903249ac86f3e6c827a85', 'model revision differs')
    for collection, name in ((rows, 'rows'), (cases, 'cases')):
        check(failures, len(collection) == 48 and {r.get('id') for r in collection} == set(EXPECTED), 'exact48 DEV36-59 ' + name + ' missing/duplicate')
    by_id = {c['id']: c for c in cases}
    for row in rows:
        identity = row['id']
        case = by_id.get(identity, {})
        check(failures, row.get('split') == case.get('split') == 'dev'
              and EXPECTED.get(identity) == (row.get('budget'), row.get('task')) == (case.get('budget'), case.get('task')),
              identity + ': case identity mismatch')
        check(failures, row.get('case_hash') == _bound.digest(case), identity + ': case hash mismatch')
        outputs = row.get('arms', {})
        check(failures, set(outputs) == set(ARMS), identity + ': all seven controls required')
        if set(outputs) != set(ARMS):
            continue
        scores = {}
        for arm, output in outputs.items():
            expected = case.get('wrong_answer' if arm == 'wrong-source' else 'answer')
            check(failures, output.get('expected') == expected and isinstance(output.get('answer'), str), identity + ':' + arm + ': answer evidence mismatch')
            score = correct(dict(answer=output.get('answer', ''), expected=expected), False)
            scores[arm] = score
            check(failures, type(output.get('exact')) is bool and output['exact'] == score, identity + ':' + arm + ': score mismatch')
            ids, lengths, ended = output.get('answer_ids'), output.get('forward_lengths'), output.get('ended')
            eos = 151645 if arm == 'source' else 2
            valid_ids = token_ids(ids)
            check(failures, valid_ids and type(ended) is bool and ended == (ids[-1] == eos) and eos not in ids[:-1], identity + ':' + arm + ': EOS/IDs inconsistent')
            check(failures, valid_ids and isinstance(lengths, list) and bool(lengths)
                  and all(type(n) is int and n > 0 for n in lengths)
                  and len(lengths) == len(ids) + (0 if ended else 1) and all(n == 1 for n in lengths[1:]), identity + ':' + arm + ': forward trace malformed')
            if arm != 'source':
                first = (row['target_positions'] + row['target_suffix_tokens'] if arm == 'native' else
                         len(manifest['target_front']) + row['target_suffix_tokens'] if arm == 'no-context' else row['target_suffix_tokens'])
                check(failures, bool(lengths) and lengths[0] == first, identity + ':' + arm + ': initial forward length differs')
            check(failures, valid_ids and output.get('first_token_id') == ids[0], identity + ':' + arm + ': first token inconsistent')
        check(failures, outputs['mapped'].get('receiver_context_prefill') is False, identity + ': mapped receiver prefill')
        check(failures, type(row.get('target_positions')) is int and row['target_positions'] > 8192
              and row['target_positions'] + row['target_suffix_tokens'] + len(outputs['mapped']['answer_ids']) <= row['budget'], identity + ': target budget invalid')
        check(failures, case.get('wrong_answer') != case.get('answer'), identity + ': unchanged counterfactual')
        a, b = outputs['native'], outputs['split-native']
        cosine, maximum = b.get('native_first_cosine'), b.get('native_first_max_abs')
        gates = dict(greedy_ids_equal=a['answer_ids'] == b['answer_ids'], both_eos=a['ended'] is True and b['ended'] is True,
                     raw_cosine_passed=finite_real(cosine) and cosine >= .999,
                     raw_maxabs_passed=finite_real(maximum) and 0 <= maximum <= .5)
        reconstruction.append(dict(id=identity, budget=row['budget'], passed=all(gates.values()), gates=gates,
                                   recorded_raw_cosine=cosine, recorded_raw_maxabs=maximum))
        if not gates['greedy_ids_equal']:
            reconstruction[-1]['greedy_difference'] = dict(native_ids=a['answer_ids'], split_native_ids=b['answer_ids'],
                                                          native_answer=a['answer'], split_native_answer=b['answer'])
        per_case.append(dict(id=identity, budget=row['budget'], task=row['task'], case_sha256=row['case_hash'],
                             correct=scores, ended={a: outputs[a]['ended'] for a in ARMS}))
    quality = {}
    for budget in BUDGETS:
        panel = [r for r in per_case if r['budget'] == budget]
        check(failures, len(panel) == 24 and all(sum(r['task'] == t for r in panel) == 8 for t in TASKS), str(budget) + ': exact24/eight per task missing')
        quality[str(budget)] = {}
        for arm in ARMS:
            result = dict(correct=sum(r['correct'][arm] for r in panel), count=len(panel),
                          terminated=sum(r['ended'][arm] for r in panel),
                          by_task={t: sum(r['correct'][arm] for r in panel if r['task'] == t) for t in TASKS})
            quality[str(budget)][arm] = result
            recorded = data['result/dev-summary.json'].get(str(budget), {}).get(arm, {})
            check(failures, all(recorded.get(k) == result[k] for k in ('correct', 'count', 'terminated')),
                  str(budget) + ':' + arm + ': summary counts mismatch')
    frozen = data.get('frozen', [])
    frozen_ok = len(frozen) == 2 and {f.get('device') for f in frozen} == {'cuda:0', 'cuda:1'} and all(
        f.get('training') is False and f.get('trainable_parameters') == 0 for f in frozen)
    return dict(directory=data['directory'], input_sha256=data['hashes'], integrity_failures=failures,
                recorded_completion_integrity_passed=not failures, quality=quality, cases=per_case,
                native_integrity=dict(passed=len(reconstruction) == 48 and all(r['passed'] for r in reconstruction),
                                      cases=reconstruction, actual_vectors_independently_recomputed=False,
                                      metric_basis='worker-recorded raw cosine/maxabs; retained greedy IDs and EOS independently checked'),
                frozen_evaluation_receipts_verified=frozen_ok,
                implementation_evidence=implementation,
                source_arm='Qwen augmented reconstructed source cache; not direct full-prompt source baseline')


def gains(control, treatment):
    result = {}
    for budget in map(str, BUDGETS):
        a, b = [r['quality'][budget]['mapped'] for r in (control, treatment)]
        delta = b['correct'] - a['correct']
        tasks = {t: b['by_task'][t] - a['by_task'][t] for t in TASKS}
        gates = dict(mapped_gain_at_least_two=delta >= 2, composition_gain_at_least_one=tasks['composition'] >= 1,
                     no_lookup_loss=tasks['lookup'] >= 0, no_prose_loss=tasks['prose'] >= 0)
        result[budget] = dict(mapped_count_gain=delta, denominator=24, task_count_gains=tasks, gates=gates,
                              task_quality_gate_passed=all(gates.values()))
    return result


def audit(control_path, treatment_path, training_path):
    failures = []
    plan = CAMPAIGN / 'NORM-BALANCED-V008-DEVELOPMENT-PLAN.md'
    design = CAMPAIGN / 'norm-balanced-v008-design-preregistered.json'
    check(failures, sha(plan) == PLAN_SHA and sha(design) == DESIGN_SHA, 'preregistered plan/design changed')
    training = Path(training_path)
    endpoint = read(training / 'result/step-00128.json')
    selection = read(training / 'result/selection.json')
    train_manifest = read(training / 'result/manifest.json')
    train_rows = read_lines(training / 'result/training.jsonl')
    check(failures, endpoint.get('sha256') == CHECKPOINTS['treatment'] and endpoint.get('metadata', {}).get('step') == 128
          and selection == dict(policy='fixed-endpoint', selected_step=128, checkpoint='step-00128.pt', final_set_used=False, dev_outcomes_used_for_selection=False), 'training fixed endpoint binding differs')
    check(failures, train_manifest['loaded_checkpoint']['sha256'] == INITIAL_SHA, 'training initialization differs')
    check(failures, len(train_rows) == 128 and [r['step'] for r in train_rows] == list(range(1, 129)), 'training128 updates missing')
    training_frozen = all(r.get('frozen_lms') == {'source': {'trainable_parameters': 0, 'populated_gradients': 0}, 'target': {'trainable_parameters': 0, 'populated_gradients': 0}} for r in train_rows)
    check(failures, training_frozen, 'training frozen-model evidence fails')
    inputs = dict(control=load_evidence(control_path))
    if treatment_path:
        inputs['treatment'] = load_evidence(treatment_path)
    reports = {arm: audit_arm(data, arm) for arm, data in inputs.items()}
    paired = treatment_path is not None
    if paired:
        a, b = [inputs[k] for k in ('control', 'treatment')]
        check(failures, {c['id']: c for c in a['result/dev-cases.jsonl']} == {c['id']: c for c in b['result/dev-cases.jsonl']}, 'paired case contents differ')
        check(failures, {r['id']: r['case_hash'] for r in a['result/dev-rows.jsonl']} == {r['id']: r['case_hash'] for r in b['result/dev-rows.jsonl']}, 'paired case hashes differ')
        for field in ('source_config', 'target_config', 'source_front', 'source_back', 'target_front', 'target_back', 'mapper_geometry', 'placement', 'dtype', 'transport'):
            check(failures, a['result/manifest.json'].get(field) == b['result/manifest.json'].get(field), 'paired runtime differs: ' + field)
    advancement = gains(reports['control'], reports['treatment']) if paired else None
    quality_pass = paired and all(r['task_quality_gate_passed'] for r in advancement.values())
    recorded_integrity = paired and not failures and all(r['recorded_completion_integrity_passed'] for r in reports.values())
    native_pass = paired and all(r['native_integrity']['passed'] for r in reports.values())
    frozen_pass = paired and training_frozen and all(r['implementation_evidence']['deployed_code_hashes_verified'] for r in reports.values())
    return dict(status='paired_complete' if paired else 'waiting_for_treatment', failures=failures, arms=reports,
                plan_sha256=sha(plan), design_sha256=sha(design), auditor_sha256=sha(__file__),
                training=dict(input_sha256={n: sha(training / n) for n in ('result/step-00128.json', 'result/selection.json', 'result/manifest.json', 'result/training.jsonl')}, frozen_all128_verified=training_frozen, checkpoint_bytes_locally_verified=False),
                advancement_by_budget=advancement, task_quality_advancement_passed=quality_pass,
                recorded_completion_integrity_passed=recorded_integrity, recorded_native_integrity_passed=native_pass,
                development_advancement_verified=quality_pass and recorded_integrity and native_pass and frozen_pass,
                limitations=['Actual first-logit vectors absent from supplied evidence; raw metrics not independently recomputed.',
                             'Checkpoint bytes not supplied; endpoint SHA is verified across worker/manifests/receipts.',
                             'Evaluation freezing is a hash-bound deployed-code invariant, not fresh tensor hashes or evaluation gradient receipts; training receipts are separate.',
                             'Actual per-call cache_position/position_ids vectors were not retained; forward lengths plus hash-bound implementation do not constitute direct position-tensor proof.',
                             'Source first-forward length lacks retained source-suffix field; only remaining trace/EOS structure checked.'],
                scientific_success=False, final_evaluated=False, latency_analysis_performed=False)


def self_test(control):
    data = load_evidence(control)
    baseline = audit_arm(data, 'control')
    assert not baseline['integrity_failures'], baseline['integrity_failures']
    tests = 0
    for kind in ('score', 'forward', 'duplicate', 'hash', 'checkpoint', 'eos'):
        changed = copy.deepcopy(data)
        row = changed['result/dev-rows.jsonl'][0]
        if kind == 'score': row['arms']['mapped']['exact'] = not row['arms']['mapped']['exact']
        elif kind == 'forward': row['arms']['mapped']['forward_lengths'][0] += 100
        elif kind == 'duplicate': changed['result/dev-rows.jsonl'][-1] = copy.deepcopy(row)
        elif kind == 'hash': row['case_hash'] = '0' * 64
        elif kind == 'checkpoint': changed['result/manifest.json']['loaded_checkpoint']['sha256'] = '0' * 64
        else: row['arms']['native']['ended'] = False
        assert audit_arm(changed, 'control')['integrity_failures'], kind
        tests += 1
    changed = copy.deepcopy(data)
    assert baseline['native_integrity']['cases'][0]['passed'] is True
    changed['result/dev-rows.jsonl'][0]['arms']['split-native']['native_first_cosine'] = .9989
    assert audit_arm(changed, 'control')['native_integrity']['cases'][0]['gates']['raw_cosine_passed'] is False
    tests += 1
    treatment = copy.deepcopy(baseline)
    for budget in map(str, BUDGETS):
        mapped = treatment['quality'][budget]['mapped']
        mapped['correct'] += 2
        mapped['by_task']['composition'] += 1
        mapped['by_task']['lookup'] += 1
    assert all(r['task_quality_gate_passed'] for r in gains(baseline, treatment).values())
    insufficient = copy.deepcopy(treatment)
    insufficient['quality']['16384']['mapped']['correct'] -= 1
    assert gains(baseline, insufficient)['16384']['task_quality_gate_passed'] is False
    insufficient = copy.deepcopy(treatment)
    insufficient['quality']['32768']['mapped']['by_task']['composition'] -= 1
    assert gains(baseline, insufficient)['32768']['task_quality_gate_passed'] is False
    treatment['quality']['32768']['mapped']['by_task']['prose'] -= 1
    assert gains(baseline, treatment)['32768']['task_quality_gate_passed'] is False
    tests += 4
    return dict(passed=tests)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', required=True)
    parser.add_argument('--treatment')
    parser.add_argument('--training', default=str(HERE / 'status-20261014T155607567211Z'))
    parser.add_argument('--output')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(args.control)))
    else:
        if not args.output:
            parser.error('--output is required')
        report = audit(args.control, args.treatment, args.training)
        with Path(args.output).open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({k: report[k] for k in ('status', 'recorded_completion_integrity_passed', 'task_quality_advancement_passed', 'development_advancement_verified')}))
