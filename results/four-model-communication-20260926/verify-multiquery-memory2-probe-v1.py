"""Verify the execution probe without using its quality outcomes for promotion."""
import hashlib
import json
import math
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parent
RUN = BASE / 'mps-qwen-phi-multiquery-memory2-probe-v1'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def strict_trace(trace, prefix=None, inputs=None):
    assert trace['cache_present'] is True
    assert trace['used_native_prefix'] is False
    assert trace['generated_native_prefix'] is False
    assert trace['prefix_tokens_forwarded'] == 0
    assert trace['cache_seq_length'] > 0
    if prefix is not None:
        assert trace['cache_seq_length'] == prefix
    if inputs is not None:
        assert trace['input_tokens'] == inputs


launch_path = BASE / 'multiquery-memory2-probe-v1-launch.json'
launch = json.loads(launch_path.read_text())
exit_record = json.loads((BASE / 'multiquery-memory2-probe-v1-exit.json').read_text())
assert exit_record['exit_code'] == 0
assert launch['execution_probe'] and not launch['quality_certified']
assert launch['hypothesis_sha256'] == sha(BASE / 'iteration-multiquery-v1-hypothesis.json')
assert launch['memory_amendment_sha256'] == sha(BASE / 'multiquery-memory2-amendment.json')
assert (RUN / 'DONE.json').exists() and not (RUN / 'FAILED.json').exists()
config = json.loads((RUN / 'config.json').read_text())
assert config['pid'] == launch['pid']
amendment = json.loads((BASE / 'multiquery-memory2-amendment.json').read_text())
assert amendment['scientific_hypothesis_sha256'] == launch['hypothesis_sha256']
assert config['execution_sources']['mesh_adapter.py'] == amendment['frozen_adapter_sha256']
a = config['arguments']
plan = json.loads((BASE / 'multiquery-memory2-probe-selection.json').read_text())
assert (a['steps'], a['eval_every'], a['queries_per_prefix']) == (plan['steps'], plan['steps'], 8)
assert (a['source'], a['target'], a['adapter_kind'], a['target_supervision']) == ('qwen3','phi3','position','online')
assert a['checkpoint'].endswith('/mps-qwen-phi-train-v2/best.pt')
audit = json.loads((BASE / 'multiquery-data-audit.json').read_text())
assert audit['passed'] and audit['implementation_sha256'] == config['execution_sources']['mesh_campaign.py']
for name, expected_hash in config['execution_sources'].items():
    assert sha(RUN / ('execution-' + name)) == expected_hash
training = rows(RUN / 'training.jsonl')
assert len(training) == plan['steps']
query_total = 0
live_deltas = []
for row, expected in zip(training, plan['expected_steps'], strict=True):
    for key in ('step', 'case_id', 'query_count'):
        assert row[key] == expected[key]
    assert row['training_query_keys'] == expected['query_keys']
    q = row['query_count']
    query_total += q
    assert len(row['query_metrics']) == q
    for key in ('loss', 'ce', 'kl', 'mse', 'grad_norm', 'step_seconds'):
        assert math.isfinite(row[key])
    assert row['grad_norm'] > 0 and row['step_seconds'] > 0
    assert row['online_teacher_forward_count'] == q
    assert math.isclose(row['ce'], sum(row['query_ce']) / q, abs_tol=1e-6)
    assert math.isclose(row['kl'], sum(row['query_kl']) / q, abs_tol=1e-6)
    assert math.isclose(row['loss'], row['ce'] + a['kl_weight'] * row['kl'] + a['mse_weight'] * row['mse'], abs_tol=2e-6)
    for index, metric in enumerate(row['query_metrics']):
        assert metric['index'] == index
        assert metric['training_query_key'] == expected['query_keys'][index]
        assert all(math.isfinite(metric[k]) for k in ('ce','kl','scaled_loss'))
        trace = metric['mapped_forward_trace']
        if isinstance(trace, list):
            assert len(trace) == 1
            trace = trace[0]
        strict_trace(trace, inputs=metric['suffix_tokens'])
    if q > 1:
        live = [m['mps_allocated_bytes_observed'] for m in row['query_metrics']]
        live_deltas.append({'step':row['step'],'case_id':row['case_id'],
                            'last_minus_first_bytes':live[-1]-live[0],
                            'max_minus_first_bytes':max(live)-live[0]})
assert query_total == plan['query_loss_items']
for step in (0,plan['steps']):
    development = rows(RUN / f'dev-step-{step:05d}.jsonl')
    assert len(development) == 8 and len({r['case_id'] for r in development}) == 8
    for row in development:
        for call in row['mapped']['forward_trace']:
            strict_trace(call)
        if row['category'] == 'natural':
            assert row['native']['scored_tokens'] == row['mapped']['scored_tokens'] == 64
            assert math.isfinite(row['nll_delta'])
        # Quality scores intentionally do not determine execution success.
files = [RUN / name for name in ('config.json','DONE.json','training.jsonl','training-coverage.json',
                                  'dev-step-00000.jsonl',f"dev-step-{plan['steps']:05d}.jsonl",f"step-{plan['steps']:05d}.pt")]
files += [launch_path, BASE / 'multiquery-memory2-probe-v1-exit.json', BASE / 'multiquery-data-audit.json',
          BASE / 'iteration-multiquery-v1-hypothesis.json', BASE / 'multiquery-memory2-amendment.json', BASE / 'multiquery-memory2-probe-selection.json', Path(__file__)]
result = {'execution_passed': True, 'quality_certified': False, 'checkpoint_promotion_allowed': False,
          'memory_amendment_sha256':sha(BASE / 'multiquery-memory2-amendment.json'),
          'adapter_sha256':amendment['frozen_adapter_sha256'],
          'completed_steps':len(training),'query_loss_items':query_total,'mapped_query_forwards_verified':query_total,
          'native_teacher_work_repeated_for_each_query':True,
          'median_step_seconds':statistics.median(r['step_seconds'] for r in training),
          'maximum_step_seconds':max(r['step_seconds'] for r in training),
          'maximum_observed_query_driver_bytes':max(r['mps_query_driver_bytes_observed_max'] for r in training),
          'maximum_driver_bytes_after_cleanup':max(r['mps_driver_bytes_after_cleanup'] for r in training),
          'observed_live_allocation_query_deltas':live_deltas,
          'measurements_are_not_peak_memory':True,
          'file_sha256':{str(p.relative_to(BASE)):sha(p) for p in files},
          'decision':'Execution validated only. Full experiment must restart from original V2 warmstart; ignore all probe checkpoints.'}
(BASE / 'multiquery-memory2-probe-v1-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
