"""Replay pinned public tokenizations; compare against the frozen failing code."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research'))
from router.research.real_kv_transfer.cross_family_alignment_fast import token_overlap_plan  # noqa: E402
from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parent
    evidence = ROOT / 'results/public-benchmarks-20261012/evidence'
    artifact = folder / 'tokenizer-offsets.json.gz'
    payload = json.loads(gzip.decompress(artifact.read_bytes()))
    frozen = json.loads((evidence / 'prepared-final/manifest.json').read_text())
    cases_file = evidence / 'prepared-final/cases.jsonl'
    assert payload['cases_sha256'] == sha(cases_file)
    assert payload['models'] == frozen['models']
    cases = {r['id']: r for r in map(json.loads, cases_file.read_text().splitlines())}
    assert len(payload['rows']) == len(cases) == 90
    assert {r['case'] for r in payload['rows']} == set(cases)
    old_file = 'research/router/research/real_kv_transfer/cross_family_alignment_fast.py'
    old_code = subprocess.check_output(['git', 'show', 'HEAD:' + old_file], cwd=ROOT)
    assert hashlib.sha256(old_code).hexdigest() == frozen['source_code_sha256'][old_file]
    old = types.ModuleType('frozen_alignment_fast')
    sys.modules[old.__name__] = old
    exec(compile(old_code, old_file, 'exec'), old.__dict__)
    predictions = [json.loads(line) for line in (evidence / 'evaluation-v2/predictions.jsonl').read_text().splitlines()]
    expected_errors = {r['case'] for r in predictions if r['arm'] == 'mapped' and r['status'] == 'error'}
    results = []
    for row in payload['rows']:
        case = cases[row['case']]
        assert row['case_sha256'] == case['case_sha256']
        assert row['text_length'] == len(case['prefix'])
        kwargs = dict(text_length=row['text_length'])
        try:
            legacy = old.token_overlap_plan(row['source'], row['target'], **kwargs)
            old_error = None
        except ValueError as error:
            legacy = None
            old_error = str(error)
        assert (legacy is None) == (row['case'] in expected_errors)
        plan = token_overlap_plan(row['source'], row['target'], **kwargs)
        sums = torch.bincount(plan.target_index, weights=plan.weight, minlength=plan.target_tokens)
        torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=2e-6)
        if legacy is not None:
            for field in ('target_index', 'source_index', 'weight'):
                assert torch.equal(getattr(legacy, field), getattr(plan, field)), (row['case'], field)

        class RecordedTokenizer:
            def __init__(self, offsets):
                self.offsets = offsets

            def __call__(self, text, **options):
                assert text == case['prefix']
                assert options == dict(add_special_tokens=False, return_offsets_mapping=True)
                return {'input_ids': list(range(len(self.offsets))), 'offset_mapping': self.offsets}

        with PrefixPreprocessor(
            RecordedTokenizer(row['source']), RecordedTokenizer(row['target']),
            source_fingerprint='pinned-source', target_fingerprint='pinned-target',
            renderer_version='frozen-public-qa',
        ) as pre:
            prepared, _ = pre.prefill(case['prefix'], lambda ids: len(ids), overlap=True)
            assert torch.equal(prepared.plan.weight, plan.weight)
            assert torch.equal(prepared.plan.source_index, plan.source_index)
            assert torch.equal(prepared.plan.target_index, plan.target_index)
        results.append({'case': row['case'], 'legacy_error': old_error,
                        'fixed_pass': True, 'unchanged_legacy_plan': legacy is not None,
                        'source_tokens': plan.source_tokens, 'target_tokens': plan.target_tokens,
                        'edges': plan.weight.numel(),
                        'max_row_sum_error': float((sums - 1).abs().max())})
    report = {
        'cases': len(results), 'fixed_pass': sum(r['fixed_pass'] for r in results),
        'reproduced_and_resolved_errors': sum(r['legacy_error'] is not None for r in results),
        'bitwise_unchanged_legacy_plans': sum(r['unchanged_legacy_plan'] for r in results),
        'by_dataset': dict(Counter(r['case'].split(':')[0] for r in results)),
        'offset_archive_sha256': sha(artifact), 'cases_sha256': sha(cases_file),
        'patched_source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (
            ROOT / old_file,
            ROOT / old_file.replace('_fast.py', '.py'),
            ROOT / old_file.replace('alignment_fast.py', 'preprocessing.py'),
        )},
        'scope': 'CPU token alignment/preprocessing replay; no language model decoding or new quality score',
        'rows': results,
    }
    (folder / 'replay-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
