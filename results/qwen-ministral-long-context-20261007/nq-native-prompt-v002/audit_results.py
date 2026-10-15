"""Offline strict DEV48 audit; no model/tokenizer loading, transforms or FINAL data."""
import argparse
from collections import Counter
import copy
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile

import prompt_variant as v

bound, h = v.bound, v.h
HERE = Path(__file__).resolve().parent
SCORING = HERE.parent / 'nq-scoring-adapter-v001'
for filename, expected in bound.SCORING_FILES.items():
    bound.regular(SCORING / filename, expected)
sys.path.insert(0, str(SCORING))
projection = importlib.import_module('projection')
scoring = importlib.import_module('fixed_decision')
for module in (projection, scoring):
    if Path(inspect.getfile(module)).resolve().parent != SCORING.resolve():
        raise ValueError('conflicting scorer module')
DEPLOYMENT_SHA = '5c69ae2387c7601ff13bd0eeab8aacca2d035e508ef26fed2d754fbad43c5ce2'
DERIVATION_SHA = 'ea321a566e957cbb3978c4f1c6d2ef9e4e2851a1d9caa78e9be3f4c173301acd'
DEFAULT_MANIFEST = HERE.parent / 'nq-native-export-v001/evidence-dev48-20261014T080046446458Z/bundle/manifest.json'
DEFAULT_DERIVATION = HERE / 'transport-v002/status-20261014T172202543345Z/result/derivation/derivation.json'


def read(path):
    def invalid(value):
        raise ValueError('nonfinite JSON: ' + value)
    return json.loads(Path(path).read_bytes(), parse_constant=invalid)


def sha(path):
    return bound.sha(Path(path).read_bytes())


def check(failures, condition, message):
    if not condition:
        failures.append(message)


def same(a, b):
    return bound.digest(a) == bound.digest(b)


def prepare_cases(manifest_path, derivation_path):
    _, originals = bound.load_manifest(manifest_path, v.MANIFEST_SHA)
    receipt = read(bound.regular(derivation_path, DERIVATION_SHA))
    prompt = v.frozen_prompt()
    if not (receipt['status'] == 'complete' and receipt['original_manifest_sha256'] == v.MANIFEST_SHA
            and receipt['plan_sha256'] == v.PLAN_SHA and receipt['prompt_sha256'] == v.PROMPT_SHA
            and receipt['original_case_ids'] == [c['id'] for c in originals]
            and len(receipt['cases']) == len(originals) == 48 and not receipt['failures']):
        raise ValueError('CPU derivation does not bind complete original DEV48')
    cases = []
    for original, entry in zip(originals, receipt['cases'], strict=True):
        if entry['id'] != original['id'] or entry['original_case_sha256'] != bound.digest(original):
            raise ValueError('original case changed or reordered')
        case = copy.deepcopy(original)
        case['audited_query_sha256'] = entry['audited_query_sha256']
        case['audited_lengths'] = entry['audited_lengths']
        case['audited_prefix_metadata']['query_sha256'] = entry['audited_query_sha256']
        for name in ('source', 'target'):
            before = original['audited_prefix_metadata']['lengths'][name]
            after = entry['derived_component_lengths'][name]
            if before['document_tokens'] != after['document_tokens']:
                raise ValueError('document token count changed')
            case['audited_prefix_metadata']['lengths'][name] = after
        bound.validate_case(case, original)
        bound.validate_prefix_audit(case, prompt)
        if bound.digest(case) != entry['derived_case_sha256']:
            raise ValueError('derived case changes exceed permitted metadata')
        cases.append(case)
    return receipt, cases


def rescore(case, output):
    raw = projection.RawModelOutput(output['raw_text'], output['finish_reason'],
                                    tuple(output['token_ids']), tuple(output['eos_token_ids']))
    answer = projection.project_prediction(case['prefix'], case['retained_token_to_character'], raw)
    return scoring.score_case(case['example_id'], answer, case['all_original_annotations'])


def check_frozen(row, failures):
    for phase in ('frozen_before', 'frozen_after'):
        value = row[phase]
        check(failures, value['training'] is False and value['training_module_count'] == 0
              and value['trainable_parameters'] == 0 and value['total_parameters'] == 13945031680
              and value['devices'] == ['cuda:1'] and value['floating_dtypes'] == ['torch.bfloat16']
              and value['source_model_loaded'] is False, row['id'] + ': invalid ' + phase)
    check(failures, row['frozen_before'] == row['frozen_after'], row['id'] + ': frozen evidence changed')


def trace_check(output, arm, lengths, failures, label):
    # Pinned Ministral single-user framing: front=(1,3), back=(4,).
    prefix, suffix = lengths['document_tokens'] + 2, lengths['query_tokens'] + 1
    check(failures, prefix + suffix == lengths['framed_input_tokens'], label + ': target framing differs')
    events = output['actual_forward_trace']
    for event in events:
        records = ([event['positions']] if event['kind'] == 'cache_rope' else
                   [event.get('cache_position'), event.get('position_ids'), *event['rotary_positions']])
        for record in filter(None, records):
            n, start = record.get('count'), record.get('first')
            valid = type(n) is int and type(start) is int and 0 < n <= 33024 and 0 <= start <= 33024
            check(failures, valid and record['last'] == start + n - 1 and record['contiguous'] is True
                  and record['sha256'] == bound.digest(list(range(start, start + n))), label + ': position digest inconsistent')
    decoded = [e['input_length'] for e in events if e['kind'] == 'decoder']
    check(failures, output['forward_lengths'] == decoded, label + ': forward lengths differ from actual trace')
    result = h.verify_trace(arm, events, prefix, suffix, 2, len(output['token_ids']), output['ended'])
    check(failures, same(result, output['position_gate']), label + ': recorded position gate mismatch')
    return result


def vector_check(path, receipt, output, failures, label):
    import torch
    before = len(failures)
    if not path.is_file():
        failures.append(label + ': actual vector missing')
        return None, dict(path=str(path), present=False, verified=False)
    digest = sha(path)
    check(failures, digest == receipt['sha256'], label + ': vector hash mismatch')
    vector = torch.load(path, map_location='cpu', weights_only=True)
    valid = isinstance(vector, torch.Tensor) and list(vector.shape) == receipt['shape'] == [131072]
    check(failures, valid and str(vector.dtype) == receipt['dtype'] == 'torch.float32', label + ': vector shape/dtype mismatch')
    if not valid or vector.dtype != torch.float32:
        return None, dict(path=str(path), present=True, sha256=digest, verified=False)
    finite = bool(torch.isfinite(vector).all())
    argmax = int(vector.argmax()) if finite else None
    check(failures, finite and bool(output['token_ids']) and argmax == output['token_ids'][0], label + ': vector finite/greedy argmax mismatch')
    return vector, dict(path=str(path), present=True, verified=len(failures) == before, sha256=digest, shape=list(vector.shape), dtype=str(vector.dtype), finite=finite, argmax=argmax)


def recorded_reconstruction(native, split, record):
    cosine, maximum = record['first_logit_cosine'], record['first_logit_max_abs']
    failures = []
    equal = native['token_ids'] == split['token_ids']
    both = native['ended'] is True and split['ended'] is True
    finite = all(type(x) in (int, float) and math.isfinite(x) for x in (cosine, maximum))
    if not equal: failures.append('greedy_ids_differ')
    if not both: failures.append('native_or_split_did_not_reach_eos')
    if native['ended'] != split['ended']: failures.append('eos_termination_differs')
    if not finite or cosine < .999: failures.append('first_logit_cosine_below_0.999')
    if not finite or maximum > .5: failures.append('first_logit_max_abs_above_0.5')
    if native.get('generation_error') or split.get('generation_error'): failures.append('generation_error')
    return dict(passed=not failures, failures=failures, first_logit_cosine=cosine, first_logit_max_abs=maximum,
                greedy_ids_equal=equal, eos_equal=native['ended'] == split['ended'], both_eos_terminated=both)


def audit(evidence, vectors, manifest, derivation_path):
    import torch
    torch.set_num_threads(2)
    evidence, panel = Path(evidence), Path(evidence) / 'result/panel'
    receipt, cases = prepare_cases(manifest, derivation_path)
    failures, numeric_differences, gate_disagreements = [], [], []
    input_hashes = dict(manifest=sha(manifest), derivation=sha(derivation_path))
    def artifact(path):
        input_hashes[str(path)] = sha(path)
        return read(path)
    supervisor = artifact(evidence / 'supervisor-status.json')
    worker = artifact(evidence / 'result/worker-receipt.json')
    launch = artifact(evidence / 'launch-receipt.json')
    terminal = artifact(panel / 'terminal.json')
    binding = artifact(panel / 'run-binding.json')
    original_preflight = evidence / 'result/original-preflight.json'
    cpu_preflight = Path(derivation_path).parent.parent / 'original-preflight.json'
    check(failures, same(artifact(original_preflight), artifact(cpu_preflight))
          and worker.get('original_preflight_sha256') == sha(original_preflight), 'original tokenizer preflight changed')
    check(failures, supervisor.get('stage') == 'completed' and supervisor.get('returncode') == 0
          and worker.get('status') == 'completed' and terminal.get('status') == 'completed' and terminal.get('rows') == 48, 'execution incomplete')
    check(failures, worker.get('deployment_sha256') == launch.get('deployment_sha256') == DEPLOYMENT_SHA
          and worker.get('derivation_sha256') == launch.get('derivation_sha256') == binding.get('derivation_sha256') == DERIVATION_SHA,
          'deployment/CPU derivation binding differs')
    check(failures, binding['original_manifest_sha256'] == v.MANIFEST_SHA and same(binding['derivation'], receipt), 'run binding differs from original/CPU inputs')
    check(failures, all(binding['runtime_binding'][name + '_revision'] == value for name, value in v.REVISIONS.items()), 'runtime model revision changed')
    check(failures, worker.get('source_weights_loaded') is False and worker.get('models_loaded') is True, 'loaded model scope differs')
    by_id, paths = {}, list(panel.glob('*/case-row.json'))
    for path in paths:
        row = artifact(path)
        check(failures, row['id'] not in by_id, 'duplicate case row: ' + row['id'])
        by_id[row['id']] = (row, path.parent)
    expected_ids = [c['id'] for c in cases]
    check(failures, len(paths) == 48 and set(by_id) == set(expected_ids), 'complete original DEV48 case set differs')
    strict_rows, local_rows, details, vector_count = [], [], [], 0
    for case in cases:
        if case['id'] not in by_id:
            continue
        row, case_dir = by_id[case['id']]
        name = case['id']
        check(failures, case_dir.name == bound.sha(name.encode()), name + ': case directory differs')
        for key in ('id', 'example_id', 'budget', 'cluster_id', 'split', 'prefix_sha256'):
            check(failures, row[key] == case[key], name + ': case identity differs: ' + key)
        for model in ('source', 'target'):
            check(failures, row[model + '_total_with_reserve'] == case['audited_lengths'][model + '_total_with_reserve'], name + ': CPU length differs')
        check(failures, row['reserve'] == 256 and set(row['arms']) == set(h.ARMS), name + ': reserve/arms differ')
        check_frozen(row, failures)
        strict = copy.deepcopy(row)
        arm_details, loaded = {}, {}
        for arm in h.ARMS:
            output = row['arms'][arm]
            check(failures, same(output, artifact(case_dir / (arm + '-output.json'))), name + ':' + arm + ': arm/row differs')
            score = rescore(case, output)
            check(failures, same(score, output['score']), name + ':' + arm + ': strict score differs')
            strict['arms'][arm]['score'] = score
            check(failures, output['eos_token_ids'] == [2] and type(output['ended']) is bool
                  and output['ended'] == bool(output['token_ids'] and output['token_ids'][-1] == 2)
                  and 2 not in output['token_ids'][:-1]
                  and output['finish_reason'] == ('error' if output['generation_error'] else 'stop' if output['ended'] else 'length'), name + ':' + arm + ': EOS envelope mismatch')
            position = trace_check(output, arm, case['audited_prefix_metadata']['lengths']['target'], failures, name + ':' + arm)
            strict['arms'][arm]['position_gate'] = position
            path = (Path(vectors) / case_dir.name if vectors else case_dir) / (arm + '-first-logits.pt')
            receipt_path = case_dir / (arm + '-vector-receipt.json')
            if receipt_path.is_file():
                tensor, vector_info = vector_check(path, artifact(receipt_path), output, failures, name + ':' + arm)
            else:
                failures.append(name + ':' + arm + ': vector receipt missing')
                tensor, vector_info = None, dict(path=str(path), present=path.is_file(), verified=False, receipt_missing=True)
            loaded[arm] = tensor
            vector_count += int(vector_info['verified'])
            arm_details[arm] = dict(score=score, positions=position, vector=vector_info,
                                   finish_reason=output['finish_reason'], ended=output['ended'])
        strict['all_position_gates_passed'] = all(a['position_gate']['passed'] for a in strict['arms'].values())
        check(failures, strict['all_position_gates_passed'] == row['all_position_gates_passed'], name + ': combined position gate differs')
        a, b = row['arms']['native'], row['arms']['split-native']
        recorded = recorded_reconstruction(a, b, row['reconstruction_gate'])
        check(failures, same(recorded, row['reconstruction_gate']), name + ': recorded reconstruction gate inconsistent')
        strict['reconstruction_gate'] = recorded
        local = copy.deepcopy(strict)
        actual = h.reconstruction(a, b, loaded['native'], loaded['split-native'])
        local['reconstruction_gate'] = actual
        if loaded['native'] is not None and loaded['split-native'] is not None:
            delta = {k: actual[k] - recorded[k] if actual[k] is not None and recorded[k] is not None else None
                     for k in ('first_logit_cosine', 'first_logit_max_abs')}
            if any(x != 0 for x in delta.values()):
                numeric_differences.append(dict(id=name, difference=delta, recorded=recorded, local_cpu=actual))
            if actual['passed'] != recorded['passed'] or actual['failures'] != recorded['failures']:
                gate_disagreements.append(dict(id=name, recorded=recorded, local_cpu=actual))
        details.append(dict(id=name, budget=case['budget'], arms=arm_details,
                            recorded_reconstruction=recorded, local_cpu_reconstruction=actual))
        strict_rows.append(strict)
        local_rows.append(local)
    summary = local_summary = None
    if len(strict_rows) == 48:
        summary = h.summarize(strict_rows, scoring)
        summary.update(prompt_variant=v.VERSION, prompt_sha256=v.PROMPT_SHA)
        check(failures, same(summary, artifact(panel / 'dev-summary.json')), 'strict aggregate/paired bootstrap summary differs')
        local_summary = h.summarize(local_rows, scoring)
        check(failures, terminal['gates_passed'] == summary['all_native_dev_gates_passed']
              and worker['native_dev_gates_passed'] == summary['all_native_dev_gates_passed'], 'terminal/worker scientific gate differs')
    if gate_disagreements:
        failures.append('local CPU versus recorded reconstruction gate disagreements')
    classifications = {}
    for budget in bound.BUDGETS:
        selected = [d for d in details if d['budget'] == budget]
        classifications[str(budget)] = {arm: dict(Counter(
            ('correct' if d['arms'][arm]['score']['is_correct'] else
             'failed: ' + str(d['arms'][arm]['score']['projection_failure']) if d['arms'][arm]['score']['projection_status'] == 'failed' else
             'abstained' if d['arms'][arm]['score']['projection_status'] == 'abstained' else 'answered_incorrect') for d in selected)) for arm in h.ARMS}
    return dict(status='complete' if len(strict_rows) == 48 and vector_count == 144 else 'incomplete',
                audit_integrity_passed=not failures and len(strict_rows) == 48 and vector_count == 144,
                failures=failures, cases_audited=len(strict_rows), strict_predictions_audited=sum(len(d['arms']) for d in details),
                actual_vectors_verified=vector_count, expected_vectors=144, classifications=classifications,
                actual_vector_files_present=sum(a['vector']['present'] for d in details for a in d['arms'].values()),
                strict_summary=summary, local_cpu_reconstruction_summary=local_summary, cases=details,
                numerical_metric_differences=numeric_differences, numerical_gate_disagreements=gate_disagreements,
                numerical_policy='Uncentered float32 CPU metrics from exact retained bytes. Platform reduction rounding is disclosed; no metric tolerance changes gates.',
                input_sha256=input_hashes, auditor_sha256=sha(__file__), scorer_sha256=bound.SCORING_FILES,
                no_answer_transform=True, final_evaluated=False, scientific_transfer_success=False,
                limitations=['Raw logits independently loaded and rehashed when present; no retokenization of raw decoded text performed.',
                             'Position evidence comprises actual runtime tensor summaries with independently verified contiguous-range hashes, not raw position tensor files.',
                             'CPU derivation token-stream hashes are bound; full token streams were not retained for independent combined input_token_sha256 recomputation.'])


def self_test():
    import torch
    receipt, cases = prepare_cases(DEFAULT_MANIFEST, DEFAULT_DERIVATION)
    assert len(cases) == 48
    case = cases[0]
    output = dict(raw_text='```json\n{"kind":"abstain"}\n```', finish_reason='stop', token_ids=[3, 2], eos_token_ids=[2])
    assert rescore(case, output)['projection_status'] == 'failed'
    output['raw_text'] = '{"kind":"abstain"}'
    assert rescore(case, output)['projection_status'] == 'abstained'
    output['finish_reason'] = 'length'
    assert rescore(case, output)['projection_status'] == 'failed'
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'vector.pt'
        vector = torch.zeros(131072, dtype=torch.float32)
        vector[3] = 1
        torch.save(vector, path)
        receipt = dict(sha256=sha(path), shape=[131072], dtype='torch.float32')
        errors = []
        vector_check(path, receipt, output, errors, 'fixture')
        assert not errors
        receipt['sha256'] = '0' * 64
        vector_check(path, receipt, output, errors, 'fixture')
        assert errors
    assert h.paired_interval([True] * 24, [False] * 24, seed=bound.SEED)['difference'] == 1
    positions = dict(count=6, first=0, last=5, contiguous=True, sha256=bound.digest(list(range(6))))
    event = dict(kind='decoder', input_length=6, cache_before=0, cache_after=6, use_cache=True,
                 returned=True, cache_position=positions, position_ids=positions, rotary_positions=[positions])
    output = dict(actual_forward_trace=[event], forward_lengths=[6], token_ids=[2], ended=True)
    output['position_gate'] = h.verify_trace('native', [event], 4, 2, 2, 1, True)
    errors = []
    trace_check(output, 'native', dict(document_tokens=2, query_tokens=1, framed_input_tokens=6), errors, 'fixture')
    assert not errors
    output['actual_forward_trace'][0]['cache_position']['sha256'] = '0' * 64
    trace_check(output, 'native', dict(document_tokens=2, query_tokens=1, framed_input_tokens=6), errors, 'fixture')
    assert errors
    print(json.dumps(dict(passed=8, original_cases_validated=48)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence')
    parser.add_argument('--vectors')
    parser.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    parser.add_argument('--derivation', default=str(DEFAULT_DERIVATION))
    parser.add_argument('--output')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not args.evidence or not args.output:
            parser.error('--evidence and --output are required')
        report = audit(args.evidence, args.vectors, args.manifest, args.derivation)
        with Path(args.output).open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({k: report[k] for k in ('status', 'audit_integrity_passed', 'cases_audited', 'strict_predictions_audited', 'actual_vectors_verified')}))
