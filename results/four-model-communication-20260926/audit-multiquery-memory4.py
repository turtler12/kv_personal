"""Verify factual coverage and native-token boundaries without loading model weights."""
import collections
import hashlib
import json
from pathlib import Path
import random
import time

from transformers import AutoTokenizer
from router.research.real_kv_transfer.mesh_campaign import training_queries
from router.research.real_kv_transfer.mesh_rendering import render_case, render_natural

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
CODE = ROOT / 'research/router/research/real_kv_transfer/mesh_campaign.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


started = time.time()
code_hash = sha(CODE)
manifest = json.loads((BASE / 'candidate-v3-frozen-local.json').read_text())
spec = manifest['models']['phi3']
tokenizer = AutoTokenizer.from_pretrained(spec['path'], use_fast=True,
                                         trust_remote_code=False, local_files_only=True)
for artifact in spec['artifact_manifest']['files']:
    if artifact['path'].startswith(('tokenizer', 'special_tokens', 'added_tokens')):
        assert sha(Path(spec['path']) / artifact['path']) == artifact['sha256']
cases = json.loads((BASE / 'data-scale-v1/train.json').read_text())
counts = collections.Counter()
coverage = {}
query_total = 0
unique_renderings = 0
max_prefix = max_total = 0
for case in cases:
    natural = 'continuation' in case
    render = render_natural if natural else render_case
    original = render(tokenizer, case)
    seen_keys = set()
    rendered_keys = set()
    for visit in range(1, 5):
        views = training_queries(case, visit, 8)
        query_total += len(views)
        for view in views:
            key = view.get('training_query_key')
            if key is not None:
                match = [r for r in case['records'] if r['key'] == key]
                assert len(match) == 1 and match[0]['value'] == view['answer']
                assert key in view['question']
                seen_keys.add(key)
            if key in rendered_keys:
                continue
            rendered_keys.add(key)
            value = render(tokenizer, view)
            assert value['prefix_ids'] == original['prefix_ids']
            assert value['geometry'] == original['geometry']
            assert view['document'] == case['document']
            prefix = len(value['prefix_ids'])
            following = len(value['continuation_ids']) if natural else len(value['suffix_ids']) + 32
            assert prefix <= manifest['maximum_prefix_tokens']
            assert prefix + following <= manifest['maximum_total_tokens']
            if natural:
                assert len(value['continuation_ids']) == 65
            max_prefix = max(prefix, max_prefix)
            max_total = max(prefix + following, max_total)
            unique_renderings += 1
    if not natural and case['category'] != 'comparison':
        assert seen_keys == {r['key'] for r in case['records']}
        coverage[case['id']] = sorted(seen_keys)
    counts['natural' if natural else case['category']] += 1
assert len(coverage) == 384
assert sum(map(len, coverage.values())) == 7128
assert query_total == 16896
probe = json.loads((BASE / 'mps-capture-qwen3-train-multiquery-memory3-probe-v1/cases.json').read_text())
probe_plan = json.loads((BASE / 'multiquery-memory4-probe-selection.json').read_text())
generator = random.Random(20260926)
order = []
visits = collections.Counter()
expected_probe = []
for step in range(1, probe_plan['steps'] + 1):
    if not order:
        order = list(range(len(probe)))
        generator.shuffle(order)
    case = probe[order.pop()]
    visits[case['id']] += 1
    views = training_queries(case, visits[case['id']], 8)
    expected_probe.append({'step': step, 'case_id': case['id'], 'query_count': len(views),
                           'query_keys': [v.get('training_query_key') for v in views]})
probe_query_total = sum(r['query_count'] for r in expected_probe)
assert probe_query_total == probe_plan['query_loss_items']
for row, planned in zip(expected_probe, probe_plan['expected_steps'], strict=True):
    assert all(planned[key] == value for key, value in row.items())
assert sha(CODE) == code_hash, 'Implementation changed during audit; rerun after completion'
result = {'passed': True, 'quality_certified': False, 'gpu_used': False,
          'model_weights_loaded': False, 'implementation_sha256': code_hash,
          'script_sha256': sha(Path(__file__)), 'train_cases_sha256': sha(BASE / 'data-scale-v1/train.json'),
          'tokenizer_artifacts_verified': True, 'category_cases': dict(counts),
          'full_schedule_query_loss_items': query_total, 'unique_facts_covered': 7128,
          'available_facts': 7128, 'unique_query_renderings': unique_renderings,
          'prefix_or_geometry_mismatches': 0, 'maximum_phi_prefix_tokens': max_prefix,
          'maximum_phi_total_tokens_with_32_generation_margin': max_total,
          'coverage': coverage, 'probe_expected_steps': expected_probe,
          'probe_expected_query_loss_items': probe_query_total,
          'probe_selection_sha256': sha(BASE / 'multiquery-memory4-probe-selection.json'),
          'seconds': time.time() - started}
(BASE / 'multiquery-memory4-data-audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('coverage','probe_expected_steps')}))
