"""Independent raw-row audit of the frozen sparse-alignment comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as stats

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTHS = (1024, 2048, 4096, 8192)
CORE = ('native', 'dense', 'sparse')
CONTROLS = ('split_native', 'wrong_source', 'wrong_native', 'source_zero', 'target_zero', 'no_context')
CHECKPOINT = 'b54d4d31709c269c5e4c6b2c03ff05a6acbf4cadf50b3c7bbb84311dcaf65174'
FINAL_SHA = '64738fda41937e4da531f4a1c16e27027fe3ea6fb56f4a289fd35cf0177a8136'
PRIOR_SHA = '8dfc00ea64552ad43cb3d02bdf5dc7ff7509d91bba319416ac452684b34e2dd9'
SCHEMA = 'cross-family-sparse-alignment-experiment/v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def normalized(text):
    require(isinstance(text, str), 'answer is not text')
    return text.casefold().strip().strip('. !\n')


def finite(value, positive=False):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value > 0 if positive else value >= 0))


def identity(prefix):
    facts = re.findall(r'The (\w+) box is (\w+)\.', prefix)
    require(len(facts) == 8, 'expected eight facts')
    # The original generator hashes the canonical ordered fact tuple.
    require(len({name for name, _ in facts}) == 8, 'expected distinct box names')
    return tuple(sorted(facts))


def behavior(row):
    return row['generated_ids'], row['terminated']


def pct(values, q):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * q)]


def check_rows(rows, cases, *, stage, controls):
    case_map = {case['id']: case for case in cases}
    require(len(case_map) == len(cases), 'duplicate case IDs')
    expected_order = []
    for case_index, case in enumerate(cases):
        for repeat in range(3):
            offset = (case_index + repeat) % 3
            for position, arm in enumerate(CORE[offset:] + CORE[:offset]):
                expected_order.append((case['id'], repeat, arm, position))
        if controls:
            expected_order.extend((case['id'], 0, arm, 3 + index)
                                  for index, arm in enumerate(CONTROLS))
    require(len(rows) == len(expected_order), 'raw row count differs from full required product')
    indexed = {}
    for row, key_order in zip(rows, expected_order, strict=True):
        key = (row.get('case'), row.get('repeat'), row.get('arm'))
        require((*key, row.get('order_index')) == key_order, f'row order/identity mismatch: {key}')
        require(key not in indexed, f'duplicate row: {key}')
        indexed[key] = row
        case = case_map[key[0]]
        arm = key[2]
        require(row.get('checkpoint_sha256') == CHECKPOINT, f'wrong checkpoint: {key}')
        require(row.get('experiment_schema_version') == SCHEMA, 'schema mismatch')
        require(row.get('experiment_stage') == stage and row.get('selection') is None, 'stage/selection mismatch')
        require(row.get('bucket') == case['bucket'], f'bucket mismatch: {key}')
        require(row.get('gold') == case['answer'] and row.get('counterfactual_gold') == case['wrong_answer'], f'gold mismatch: {key}')
        require(row.get('evaluator_arm') == ('mapped' if arm in ('dense', 'sparse') else arm), 'evaluator arm mismatch')
        is_core = arm in CORE
        require(row.get('measurement') == ('outer_boundary_cold_source_first_logit' if is_core else 'quality_control_instrumented'), 'measurement mismatch')
        require(row.get('timing_mode') == ('end_to_end_noninstrumented' if is_core else 'instrumented_breakdown'), 'instrumentation mismatch')
        require((row.get('stage_ms') is None) if is_core else isinstance(row.get('stage_ms'), dict), 'stage times mixed with outer-only latency')
        require(row.get('finite_logits') is True, f'nonfinite logits: {key}')
        require(finite(row.get('total_first_logit_ms'), True) and finite(row.get('decode_ms')), 'invalid timings')
        require(finite(row.get('gold_first_token_nll')), 'invalid first-token NLL')
        require(isinstance(row.get('terminated'), bool), 'invalid EOS flag')
        ids = row.get('generated_ids')
        require(isinstance(ids, list) and 0 <= len(ids) <= 8 and all(type(x) is int and x >= 0 for x in ids), 'invalid generated token IDs')
        require(row.get('generated_tokens') == ids, 'generated token aliases differ')
        # evaluate_one intentionally omits the final EOS token from generated_ids.
        require(len(ids) < 8 if row['terminated'] else len(ids) == 8, 'termination disagrees with max-new-token contract')
        require(not any(x in (151643, 151645) for x in ids), 'EOS should be omitted from generated_ids')
        for flag, gold in [('correct', case['answer']), ('counterfactual_correct', case['wrong_answer'])]:
            expected = row['terminated'] and normalized(row['answer']) == normalized(gold)
            require(row.get(flag) is expected, f'stored correctness mismatch: {key} {flag}')
        for field in ('source_tokens', 'target_prefix_tokens', 'suffix_tokens', 'prefix_cache_tokens', 'first_result_cache_tokens', 'final_cache_tokens', 'target_input_tokens'):
            require(type(row.get(field)) is int and row[field] >= 0, f'invalid {field}')
        if stage == 'fresh_final' and 'source_tokens' in case:
            expected_source = case['source_tokens'] if arm in ('dense', 'sparse', 'wrong_source', 'source_zero', 'target_zero') else 0
            require(row['source_tokens'] == expected_source, 'source tokens differ from frozen tokenizer result')
            require(row['target_prefix_tokens'] == case['target_prefix_tokens'], 'target tokens differ from frozen tokenizer result')
        trace = row.get('target_forward_lengths')
        require(isinstance(trace, list) and len(trace) > 0 and all(type(x) is int and x > 0 for x in trace), 'invalid target trace')
        first_forwards = 2 if arm == 'split_native' else 1
        require(all(x == 1 for x in trace[first_forwards:]), 'decode is not one-token steps')
        expected_decode = len(ids) if row['terminated'] else len(ids) - 1
        require(len(trace) == first_forwards + expected_decode, 'generation trace disagrees with output/EOS')
        require(row['first_result_cache_tokens'] == row['prefix_cache_tokens'] + row['target_input_tokens'], 'first result cache geometry mismatch')
        require(row['final_cache_tokens'] == row['first_result_cache_tokens'] + len(trace) - first_forwards, 'final cache geometry mismatch')
        if arm in ('dense', 'sparse', 'wrong_source', 'source_zero', 'target_zero'):
            require(row['target_context_prefilled'] is False, 'transfer prefills target context')
            require(trace[0] == row['suffix_tokens'] == row['target_input_tokens'], 'transfer processes more than question')
            require(row['prefix_cache_tokens'] == row['target_prefix_tokens'], 'translated cache truncation')
        elif arm == 'no_context':
            require(row['prefix_cache_tokens'] == 0 and row['target_context_prefilled'] is False, 'no-context arm has context')
        else:
            require(row['target_context_prefilled'] is True, 'native arm missing native prefix')
    return indexed


def arm_metrics(rows):
    unique = [row for row in rows if row['repeat'] == 0]
    times = [row['total_first_logit_ms'] for row in rows]
    return dict(unique_case_count=len(unique), timing_observation_count=len(rows),
                correct=sum(row['correct'] for row in unique),
                accuracy=stats.mean(row['correct'] for row in unique),
                counterfactual_accuracy=stats.mean(row['counterfactual_correct'] for row in unique),
                all_finite_logits=all(row['finite_logits'] for row in rows),
                median_total_first_logit_ms=stats.median(times),
                p95_total_first_logit_ms=pct(times, .95))


def paired(indexed, cases, candidate, baseline, bootstrap=False):
    by_case = []
    deltas = []
    for case in cases:
        saved = []
        for repeat in range(3):
            a = indexed[(case['id'], repeat, candidate)]['total_first_logit_ms']
            b = indexed[(case['id'], repeat, baseline)]['total_first_logit_ms']
            saved.append(100 * (1 - a / b))
            deltas.append(a - b)
        by_case.append(saved)
    result = dict(pair_count=len(deltas), median_delta_ms=stats.median(deltas),
                  p95_delta_ms=pct(deltas, .95),
                  median_percent_saved=float(np.median(by_case)))
    if bootstrap:
        array = np.asarray(by_case)
        rng = np.random.default_rng(20261002271)
        samples = array[rng.integers(0, len(cases), (5000, len(cases)))].reshape(5000, -1)
        result['case_cluster_95pct_ci_percent_saved'] = np.quantile(np.median(samples, axis=1), [.025, .975]).tolist()
    return result


def summary(rows, cases, indexed, controls, bootstrap=False):
    arms = CORE + CONTROLS if controls else CORE
    metrics = {arm: arm_metrics([r for r in rows if r['arm'] == arm]) for arm in arms}
    comparisons = {f'{a}_vs_{b}': paired(indexed, cases, a, b, bootstrap)
                   for a, b in [('dense', 'native'), ('sparse', 'native'), ('sparse', 'dense')]}
    return {'arms': metrics, 'paired': comparisons}


def reconcile(reported, actual, path='summary'):
    """Every reported metric must equal the independently computed counterpart."""
    for key, value in actual.items():
        if key not in reported:
            require(key in {'correct', 'p95_total_first_logit_ms', 'case_cluster_95pct_ci_percent_saved', 'quality_gates'}, path + ' missing ' + key)
            continue
        observed = reported[key]
        if isinstance(value, dict):
            reconcile(observed, value, path + '.' + key)
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            require(isinstance(observed, (int, float)) and math.isclose(observed, value, abs_tol=1e-9, rel_tol=1e-9), path + '.' + key)
        else:
            require(observed == value, path + '.' + key)


def quality_gates(rows, cases, indexed, metrics):
    exact = all(behavior(indexed[(c['id'], r, 'dense')]) == behavior(indexed[(c['id'], r, 'sparse')]) for c in cases for r in range(3))
    gates = {'native_accuracy_at_least_95pct': metrics['native']['accuracy'] >= .95,
             'sparse_native_gap_at_most_5pp': metrics['native']['accuracy'] - metrics['sparse']['accuracy'] <= .05 + 1e-12,
             'sparse_dense_exact_generated_tokens_and_eos': exact}
    if 'split_native' in metrics:
        gates.update(native_split_exact=all(behavior(indexed[(c['id'], 0, 'native')]) == behavior(indexed[(c['id'], 0, 'split_native')]) for c in cases),
                     wrong_source_counterfactual_at_least_90pct=metrics['wrong_source']['counterfactual_accuracy'] >= .90,
                     wrong_native_counterfactual_at_least_95pct=metrics['wrong_native']['counterfactual_accuracy'] >= .95)
        for arm in ('source_zero', 'target_zero', 'no_context'):
            gates[f'{arm}_accuracy_at_most_40pct'] = metrics[arm]['accuracy'] <= .40
        gates['counterfactual_geometry_equal'] = all(indexed[(c['id'], 0, 'sparse')][f] == indexed[(c['id'], 0, 'wrong_source')][f] for c in cases for f in ('source_tokens', 'target_prefix_tokens', 'suffix_tokens', 'prefix_cache_tokens', 'target_input_tokens'))
    return gates


def validate_runtime_config(config, done):
    require(config['checkpoint_step'] == 512, 'wrong checkpoint step')
    require(config['schema_version'] == SCHEMA and config['lengths'] == list(LENGTHS), 'schema/length mismatch')
    require(config['selection'] is None and done['selection'] is None, 'fixed comparison must not select a variant')
    variants = config['variants']
    require(variants['dense']['name'] == 'optimized_bf16_chunk8' and variants['sparse']['name'] == 'optimized_sparse_bf16_chunk8', 'wrong runtime variants')
    dense_config, sparse_config = variants['dense']['config'], variants['sparse']['config']
    require(set(dense_config) == set(sparse_config), 'variant configuration keys differ')
    require([k for k in dense_config if dense_config[k] != sparse_config[k]] == ['alignment_mode'], 'variants differ outside alignment')
    require(dense_config['alignment_mode'] == 'dense' and sparse_config['alignment_mode'] == 'sparse', 'wrong alignment modes')
    require(dense_config['precision'] == 'bf16_folded' and dense_config['metadata_overlap'] is True and dense_config['cache_builder'] == 'batched' and dense_config['compile_mapper'] is False and dense_config['layer_chunk_size'] == 8, 'unexpected frozen optimization configuration')
    for key, expected in {'dev_count': 2, 'final_count': 64, 'timing_repeats': 3, 'expected_step': 512, 'layer_chunk_size': 8, 'target_first_gpu_layers': 6, 'target_revision': '9216db5781bf21249d130ec9da846c4624c16137',
                          'source_device': 'cuda:0', 'mapper_device': 'cuda:0', 'target_device': 'cuda:1',
                          'attention': 'sdpa', 'target_dtype': 'bfloat16'}.items():
        require(config['arguments'][key] == expected, 'unexpected config: ' + key)


def audit(result_dir):
    require(not (result_dir / 'FAILED.json').exists(), 'attempt contains FAILED.json')
    require((result_dir / 'DONE.json').is_file(), 'DONE.json is required')
    config, done = read(result_dir / 'config.json'), read(result_dir / 'DONE.json')
    require(config['checkpoint_sha256'] == done['checkpoint_sha256'] == CHECKPOINT, 'checkpoint differs from frozen step512')
    validate_runtime_config(config, done)
    require(sha(HERE / 'final-cases.json') == config['final_cases_sha256'] == FINAL_SHA, 'frozen final hash mismatch')
    require(config['prior_final_sha256'] == PRIOR_SHA, 'prior final exclusion mismatch')
    final_manifest = read(result_dir / 'final/manifest.json')
    require(final_manifest['input_sha256'] == FINAL_SHA and final_manifest['prior_final_sha256'] == PRIOR_SHA, 'result manifest mismatch')
    require(final_manifest['checkpoint_sha256'] == CHECKPOINT and final_manifest['selection'] is None, 'result manifest checkpoint/selection mismatch')
    deployment = read(HERE / 'deploy-v2-manifest.json')
    for name, digest in config['source_code_sha256'].items():
        require(deployment['research/router/research/real_kv_transfer/' + name] == digest, 'source code differs from immutable deployment')
    artifact_paths = {'config': 'config.json', 'development_summary': 'development/summary.json', 'final_rows': 'final/rows.jsonl', 'final_summary': 'final/summary.json'}
    require(set(done['artifact_sha256']) == set(artifact_paths), 'DONE lacks required artifact binding')
    for name, digest in done['artifact_sha256'].items():
        require(sha(result_dir / artifact_paths[name]) == digest, 'DONE artifact hash mismatch: ' + name)
    prior_root = HERE.parent / 'cross-family-scale-20261001/remote-evidence/campaign-32b-recovery-v1/32b-full-expandable-l6'
    for name, digest in config['original_protocol_sha256'].items():
        require(sha(prior_root / name) == digest, 'original protocol changed: ' + name)
    model_hashes = read(prior_root / 'config.json')['model_config_hashes']
    require(config['fingerprints']['source_config'] == model_hashes['source'], 'source model configuration changed')
    require(config['fingerprints']['target_config'] == model_hashes['target'], 'target model configuration changed')
    old_cases = []
    for split in ('train', 'dev', 'test', 'warmup'):
        old_cases.extend(read(prior_root / (split + '-cases.json')))
    prior_final = HERE.parent / 'cross-family-speed-20261002/final-cases.json'
    require(sha(prior_final) == PRIOR_SHA, 'local prior final changed')
    old_cases.extend(read(prior_final))
    extra_inputs = [HERE.parent / 'cross-family-sparse-20261002/final-cases.json']
    extra_inputs.extend(HERE.parent / 'cross-family-scale-20261001/remote-evidence/campaign-v2/14b-full' / (split + '-cases.json') for split in ('train', 'dev', 'test', 'warmup'))
    frozen_inputs = read(HERE / 'independent-manifest-validation.json')['input_hashes']
    for extra in extra_inputs:
        require(sha(extra) in frozen_inputs.values(), 'historical exclusion input hash changed')
        old_cases.extend(read(extra))
    forbidden = {identity(c[f]) for c in old_cases for f in ('prefix', 'wrong_prefix')}
    cases = read(HERE / 'final-cases.json')
    require(len(cases) == 256 and len({c['id'] for c in cases}) == 256, 'final case cardinality')
    require(Counter(c['bucket'] for c in cases) == Counter({b: 64 for b in LENGTHS}), 'final length cardinality')
    require(len({c['base_id'] for c in cases}) == 64, 'final fact-set cardinality')
    require(not ({identity(c[f]) for c in cases for f in ('prefix', 'wrong_prefix')} & forbidden), 'final identity leakage')
    for base in {c['base_id'] for c in cases}:
        group = [c for c in cases if c['base_id'] == base]
        require({c['bucket'] for c in group} == set(LENGTHS), 'fact set lacks length bucket')
        require(len({identity(c['prefix']) for c in group}) == len({identity(c['wrong_prefix']) for c in group}) == 1, 'facts vary across lengths')
    ordered = [c for b in LENGTHS for c in cases if c['bucket'] == b]
    require(final_manifest['selected_ids'] == [c['id'] for c in ordered], 'final ID order mismatch')
    preflight = read(result_dir / 'preflight/summary.json')
    require(preflight['bucket'] == 8192 and all(preflight['gates'].values()), '8K preflight did not pass')
    for value in preflight['numerical'].values():
        require(value['all_finite'] is True and finite(value['max_abs_diff']) and finite(value['mean_abs_diff']), 'numerical preflight invalid')
    dev_cases = read(result_dir / 'development/cases.json')
    require(len(dev_cases) == 64 and Counter(c['bucket'] for c in dev_cases) == Counter({b: 16 for b in LENGTHS}), 'development cardinality')
    original_dev = read(prior_root / 'dev-cases.json')
    original_dev_ids = {identity(c['prefix']) for c in original_dev}
    require(all(identity(c['prefix']) in original_dev_ids for c in dev_cases), 'development uses new/final facts')
    dev_rows = jsonl(result_dir / 'development/rows.jsonl')
    dev_index = check_rows(dev_rows, dev_cases, stage='development', controls=False)
    dev_summary = summary(dev_rows, dev_cases, dev_index, False)
    reconcile(read(result_dir / 'development/summary.json'), dev_summary)
    require(all(behavior(dev_index[(c['id'], r, 'dense')]) == behavior(dev_index[(c['id'], r, 'sparse')]) for c in dev_cases for r in range(3)), 'development exact parity failed')
    rows = jsonl(result_dir / 'final/rows.jsonl')
    index = check_rows(rows, ordered, stage='fresh_final', controls=True)
    final = summary(rows, ordered, index, True)
    final['per_bucket'] = {}
    for b in LENGTHS:
        subset = [c for c in ordered if c['bucket'] == b]
        subrows = [r for r in rows if r['bucket'] == b]
        bucket = summary(subrows, subset, index, True, bootstrap=True)
        bucket['quality_gates'] = quality_gates(subrows, subset, index, bucket['arms'])
        final['per_bucket'][str(b)] = bucket
    reported = read(result_dir / 'final/summary.json')
    reconcile(reported, final)
    require(reported['case_count'] == 256 and reported['repeats'] == 3, 'summary cardinality mismatch')
    gates = quality_gates(rows, ordered, index, final['arms'])
    require(reported['gates']['dense_sparse_generated_token_eos_exact'] == gates['sparse_dense_exact_generated_tokens_and_eos'], 'reported parity mismatch')
    return {'validation_passed': True,
            'quality_acceptance_passed': all(gates.values()) and all(all(x['quality_gates'].values()) for x in final['per_bucket'].values()),
            'quality_gates': gates, 'metrics': final, 'preflight': preflight,
            'raw_rows': len(rows), 'development_rows': len(dev_rows),
            'percentile_method': 'sorted[round((n-1)*q)]',
            'uncertainty_method': '5000 bootstrap resamples of 64 case clusters within length, preserving 3 repeats; seed20261002271 (same fixed bootstrap algorithm as14B)',
            'scope': 'Synthetic box-color recall,64 facts reused across4 lengths; >1K extrapolation; coldsource+metadata; first-logit walltime on2H100 with resident services',
            'hashes': {str(p.relative_to(result_dir)): sha(p) for p in result_dir.rglob('*') if p.is_file()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        value = audit(args.result_dir)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        value = {'validation_passed': False, 'error': str(exc)}
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: value[k] for k in ('validation_passed', 'quality_acceptance_passed', 'error') if k in value}))
    return 0 if value['validation_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
