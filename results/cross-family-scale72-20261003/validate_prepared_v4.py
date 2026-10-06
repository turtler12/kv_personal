"""CPU-only independent audit of the frozen FP64-ridge successor."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


PARENT_PREFILL_SHA256 = '542ba2ee0813eac1f519889013205e83db3e19f28d3ab3f5c18e0919fda2f399'
PREFILL_MANIFEST_PATH = 'research/router/research/real_kv_transfer/cross_family_prefill.py'


def facts(prefix):
    pairs = sorted(re.findall(r'The (\w+) box is (\w+)\.', prefix))
    assert len(pairs) == len(dict(pairs)) == 8, 'malformed fact set'
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--excluded', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign
    config, prepared = read(root / 'config.json'), read(root / 'prepare/DONE.json')
    iteration = read(root / 'iteration.json')
    assert config['train_count'] == 128 and config['steps'] == 512
    assert iteration['parent_campaign'] == 'campaign-v5'
    assert iteration['schema_version'] == 'scale72-fp64-ridge/v1'
    parent = root.parent / 'campaign-v5'
    assert not (parent / 'final').exists()
    assert sha(parent / 'development/REJECTED.json') == iteration['parent_verdict_sha256']
    assert sha(root.parent / 'campaign-v5-supervisor.json') == iteration['parent_supervisor_sha256']
    assert not (parent / 'final').exists()
    expected_policy = {
        'normalization': 'fp32', 'accumulation': 'fp64', 'statistics': 'normalized_by_rows',
        'solve': 'fp64_cholesky', 'chunk_rows': 8192, 'state_dtype': 'fp32',
        'regularization_objective_unchanged': True,
    }
    assert config.get('ridge_fit_policy') == expected_policy
    assert iteration.get('ridge_fit_policy') == expected_policy
    parent_config = read(parent / 'config.json')
    assert set(config) == set(parent_config) | {'ridge_fit_policy'}
    for name, value in parent_config.items():
        if name not in {'source_code_sha256', 'excluded_identities'}:
            assert config[name] == value, name
    assert config['excluded_identities']['sha256'] == parent_config['excluded_identities']['sha256']
    old_hashes, new_hashes = parent_config['source_code_sha256'], config['source_code_sha256']
    assert set(new_hashes) == set(old_hashes) | {'cross_family_prefill.py'}
    for name in old_hashes:
        if name != 'cross_family_scale72.py':
            assert new_hashes[name] == old_hashes[name], name
    parent_source = Path(parent_config['excluded_identities']['path']).parent
    parent_manifest = read(parent_source / 'deployment-manifest.json')
    parent_prefill = parent_manifest['files'][PREFILL_MANIFEST_PATH]
    assert parent_prefill == PARENT_PREFILL_SHA256
    assert iteration.get('parent_prefill_source_sha256') == parent_prefill
    source_root = Path(config['excluded_identities']['path']).parent
    assert source_root.name == 'src-v5'
    source_manifest = read(source_root / 'deployment-manifest.json')
    assert source_manifest['version'] == 'src-v5'
    assert new_hashes['cross_family_prefill.py'] == source_manifest['files'][PREFILL_MANIFEST_PATH]
    assert new_hashes['cross_family_prefill.py'] != parent_prefill
    assert iteration.get('changed_source_modules') == ['cross_family_prefill.py', 'cross_family_scale72.py']
    assert iteration.get('added_source_hash_keys') == ['cross_family_prefill.py']
    assert iteration.get('scientific_change') == 'FP64 ridge accumulation and solve; same objective and paired training'
    assert iteration.get('training_initialization') == 'fresh ridge fit and fresh AdamW; no checkpoint warm-start'
    assert iteration.get('inherited_stages') == []
    assert iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
    assert iteration.get('final_has_not_run') is True
    audit_path = root.parent / 'independent-ridge-diagnostic-v1-validation.json'
    ridge_audit = read(audit_path)
    assert ridge_audit.get('schema_version') == 'independent-scale72-ridge-diagnostic-validation/v1'
    assert ridge_audit.get('validation_passed') is True
    assert ridge_audit.get('numerical_defect_confirmed') is True
    assert ridge_audit.get('fp64_repair_supported') is True
    diagnostic_paths = {
        'ridge_diagnostic_result_sha256': root.parent / 'ridge-diagnostic-v1/result.json',
        'ridge_diagnostic_done_sha256': root.parent / 'ridge-diagnostic-v1/DONE.json',
        'ridge_diagnostic_supervisor_sha256': root.parent / 'ridge-diagnostic-v1-supervisor.json',
        'ridge_diagnostic_exit_sha256': root.parent / 'ridge-diagnostic-v1-exit.json',
    }
    audit_names = {
        'ridge_diagnostic_result_sha256': 'result', 'ridge_diagnostic_done_sha256': 'done',
        'ridge_diagnostic_supervisor_sha256': 'supervisor_receipt',
        'ridge_diagnostic_exit_sha256': 'exit_receipt',
    }
    assert iteration.get('ridge_diagnostic_independent_audit_sha256') == sha(audit_path)
    for field, path in diagnostic_paths.items():
        assert iteration.get(field) == sha(path), field
        assert ridge_audit['artifact_sha256'].get(audit_names[field]) == sha(path), field
    assert read(diagnostic_paths['ridge_diagnostic_done_sha256'])['result_sha256'] == sha(diagnostic_paths['ridge_diagnostic_result_sha256'])
    assert read(diagnostic_paths['ridge_diagnostic_supervisor_sha256']).get('status') == 'complete'
    assert read(diagnostic_paths['ridge_diagnostic_supervisor_sha256']).get('exit_code') == 0
    assert read(diagnostic_paths['ridge_diagnostic_exit_sha256']).get('exit_code') == 0
    for name in ('train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json'):
        assert sha(root / 'data' / name) == sha(parent / 'data' / name)
    training = read(root / 'data/train.json')
    assert training == read(parent / 'data/train.json')
    assert len(training) == 512 and len({row['base_id'] for row in training}) == 128
    assert prepared['config_sha256'] == sha(root / 'config.json')
    assert prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json')
    assert prepared['excluded_identities_sha256'] == sha(args.excluded)
    for name, expected in read(root / 'data/hashes.json').items():
        assert sha(root / 'data' / name) == expected, name
    excluded = set(read(args.excluded))
    assert len(excluded) == 1004
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU audit must hide CUDA'
    from transformers import AutoTokenizer
    import torch
    assert not torch.cuda.is_initialized(), 'CPU audit must not initialize CUDA'
    source, target = [AutoTokenizer.from_pretrained(config[k], local_files_only=True)
                      for k in ('source', 'target')]
    owners, counts, lengths = {}, {}, {}
    for split, bases in [('train', 128), ('dev', 16), ('test', 64), ('warmup', 4), ('final', 64)]:
        cases = read(root / 'data' / (split + '.json'))
        buckets = config['final_lengths'] if split == 'final' else config['train_buckets']
        assert Counter(c['bucket'] for c in cases) == Counter({b: bases for b in buckets})
        assert len({c['id'] for c in cases}) == len(cases)
        groups = defaultdict(list)
        for case in cases:
            groups[case['base_id']].append(case)
            for field, id_field in [('prefix', 'original_identity'), ('wrong_prefix', 'wrong_identity')]:
                value = digest(facts(case[field]))
                assert case[id_field] == value and value not in excluded
                owner = 'test' if split == 'final' else split
                assert owners.get(value, owner) == owner, 'split identity leakage'
                owners[value] = owner
            assert case['original_identity'] != case['wrong_identity']
            name = re.search(r'What color is the (\w+) box\?', case['suffix']).group(1)
            assert dict(facts(case['prefix']))[name] == case['answer']
            assert dict(facts(case['wrong_prefix']))[name] == case['wrong_answer']
            src, tgt = [t.encode(case['prefix'], add_special_tokens=False) for t in (source, target)]
            wrong_src, wrong_tgt = [t.encode(case['wrong_prefix'], add_special_tokens=False) for t in (source, target)]
            assert len(src) == len(wrong_src) == case['source_tokens']
            assert len(tgt) == len(wrong_tgt) == case['target_prefix_tokens']
            assert digest(src) == case['source_token_hash'] and digest(tgt) == case['target_token_hash']
            assert case['bucket'] <= len(tgt) < case['bucket'] + 12
            suffix = target.encode(case['suffix'], add_special_tokens=False)
            answer = target.encode(case['answer'], add_special_tokens=False)
            assert tgt + suffix == target.encode(case['prefix'] + case['suffix'], add_special_tokens=False)
            assert suffix + answer == target.encode(case['suffix'] + case['answer'], add_special_tokens=False)
            if split == 'final':
                assert digest(wrong_src) == case['wrong_source_token_hash']
                assert digest(wrong_tgt) == case['wrong_target_token_hash']
        assert len(groups) == bases
        for group in groups.values():
            assert {c['bucket'] for c in group} == set(buckets)
            assert len({c['original_identity'] for c in group}) == len({c['wrong_identity'] for c in group}) == 1
        counts[split] = len(cases)
        lengths[split] = {str(b): [min(c['target_prefix_tokens'] for c in cases if c['bucket'] == b),
                                  max(c['target_prefix_tokens'] for c in cases if c['bucket'] == b)] for b in buckets}
    from router.research.real_kv_transfer import cross_family_scale72 as campaign
    from router.research.real_kv_transfer.cross_family_scale_data import expand_questions
    assert config['training_context_policy'] == campaign.PAIRED_TRAINING_POLICY
    derived = []
    for original in training:
        counterfactual = campaign._counterfactual_training_case(original, source, target)
        assert counterfactual['prefix'] == original['wrong_prefix']
        assert counterfactual['wrong_prefix'] == original['prefix']
        assert counterfactual['original_identity'] == original['wrong_identity']
        assert counterfactual['wrong_identity'] == original['original_identity']
        questions = expand_questions([counterfactual])
        assert len(questions) == 8
        assert sum(q['answer'] != q['wrong_answer'] for q in questions) == 2
        for question in questions:
            name = re.search(r'What color is the (\w+) box\?', question['suffix']).group(1)
            assert dict(facts(counterfactual['prefix']))[name] == question['answer']
            assert dict(facts(counterfactual['wrong_prefix']))[name] == question['wrong_answer']
            assert len(target.encode(question['answer'], add_special_tokens=False)) == 1
        for field, token_field in [('prefix', ''), ('wrong_prefix', 'wrong_')]:
            src = source.encode(counterfactual[field], add_special_tokens=False)
            tgt = target.encode(counterfactual[field], add_special_tokens=False)
            assert len(src) == counterfactual['source_tokens']
            assert len(tgt) == counterfactual['target_prefix_tokens']
            assert digest(src) == counterfactual[token_field + 'source_token_hash']
            assert digest(tgt) == counterfactual[token_field + 'target_token_hash']
        derived.append(counterfactual)
    derived_path = root / 'prepare/derived-counterfactual-cases.json'
    with derived_path.open('x') as stream:
        json.dump(derived, stream, indent=2, sort_keys=True)
        stream.write('\n')
    assert len(owners) == prepared['frozen_identity_count'] == 424
    assert not torch.cuda.is_initialized()
    result = {'validation_passed': True, 'gpu_used': False, 'rows_per_split': counts,
              'frozen_identities': len(owners), 'historical_exclusions': len(excluded),
              'target_token_ranges': lengths, 'config_sha256': sha(root / 'config.json'),
              'iteration_sha256': sha(root / 'iteration.json'),
              'evaluation_data_byte_identical': True,
              'original_training_rows_retained': 512,
              'derived_counterfactual_cases': len(derived),
              'total_training_contexts': len(training) + len(derived),
              'questions_per_update': 16, 'supervised_tokens_per_update': 32,
              'derived_counterfactual_sha256': sha(derived_path),
              'ridge_diagnostic_independent_audit_sha256': sha(audit_path),
              'ridge_diagnostic_result_sha256': sha(diagnostic_paths['ridge_diagnostic_result_sha256']),
              'ridge_diagnostic_done_sha256': sha(diagnostic_paths['ridge_diagnostic_done_sha256']),
              'ridge_diagnostic_supervisor_sha256': sha(diagnostic_paths['ridge_diagnostic_supervisor_sha256']),
              'ridge_diagnostic_exit_sha256': sha(diagnostic_paths['ridge_diagnostic_exit_sha256']),
              'audit_script_sha256': sha(Path(__file__))}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
