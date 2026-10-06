"""CPU-only independent audit of the one-factor rank-128 successor."""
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



def facts(prefix):
    pairs = sorted(re.findall(r'The (\w+) box is (\w+)\.', prefix))
    assert len(pairs) == len(dict(pairs)) == 8, 'malformed fact set'
    return pairs


def runtime_repair(root):
    base = root.parent
    paths = {
        'failed_prepare_launch_sha256': base / 'prepare-v8-launch.json',
        'failed_prepare_supervisor_sha256': base / 'prepare-v8-supervisor.json',
        'failed_prepare_exit_sha256': base / 'prepare-v8-exit.json',
        'failed_prepare_log_sha256': base / 'prepare-v8.log',
    }
    assert not (base / 'campaign-v8').exists()
    assert not (base / 'campaign-v8-supervisor.json').exists()
    assert not (base / 'campaign-v8-launch.json').exists()
    supervisor, exit_receipt = read(paths['failed_prepare_supervisor_sha256']), read(paths['failed_prepare_exit_sha256'])
    launch = read(paths['failed_prepare_launch_sha256'])
    assert launch['campaign'] == 'campaign-v8' and launch['source'] == 'src-v7' and launch['gpu_used'] is False
    assert supervisor['status'] == 'failed' and supervisor['last_exit_code'] == 1 and supervisor['gpu_used'] is False
    assert exit_receipt['exit_code'] == 1 and exit_receipt['gpu_used'] is False
    assert supervisor['completed'] == exit_receipt['completed']
    assert len(supervisor['completed']) == 1 and supervisor['completed'][0]['exit_code'] == 1
    log = paths['failed_prepare_log_sha256'].read_text()
    assert 'missing parent evidence' in log and 'campaign-v7-development-tokenizer-audit.json' in log
    assert sha(base / 'campaign-v7-development-tokenizer-audit.json') == '4222837597732da7fdb7ba08ea0afa37347d44776f29e9e48e9806f7ea2e46f7'
    values = {field: sha(path) for field, path in paths.items()}
    assert values == {
        'failed_prepare_launch_sha256': 'd3dbaaa8415f06429975b692ffe54fab2405881da46454c18fed48b0d393b13b',
        'failed_prepare_supervisor_sha256': '2cd41fa3c3f9cbd9733621e3958dbacc1b5353dd8cd32213928b0ce4e6cfc035',
        'failed_prepare_exit_sha256': 'e555bbdc0b35470ff0f68ad98722c8596382ced0cb8c320388ec890552acbbaf',
        'failed_prepare_log_sha256': 'd5ca97eb7530f5e479759ec36700c8bf81cc1d9376595247c8d6c655afafe8c2',
    }
    return {
        'schema_version': 'scale72-rank128-runtime-repair/v1',
        'predecessor_source_version': 'src-v7',
        'predecessor_campaign': 'campaign-v8',
        **values,
        'failed_stage': 'prepare',
        'failed_exit_code': 1,
        'gpu_used': False,
        'predecessor_output_absent': True,
        'repair': 'stage the omitted parent tokenizer-audit evidence; scientific protocol unchanged',
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--excluded', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign
    config, prepared = read(root / 'config.json'), read(root / 'prepare/DONE.json')
    iteration = read(root / 'iteration.json')
    repair = runtime_repair(root)
    assert iteration.get('runtime_repair') == prepared.get('runtime_repair') == repair
    assert config['train_count'] == 128 and config['steps'] == 512
    assert iteration['parent_campaign'] == 'campaign-v7'
    assert iteration['schema_version'] == 'scale72-rank128/v1'
    parent = root.parent / 'campaign-v7'
    assert not (parent / 'final').exists()
    assert sha(parent / 'development/REJECTED.json') == iteration['parent_verdict_sha256']
    assert sha(root.parent / 'campaign-v7-supervisor.json') == iteration['parent_supervisor_sha256']
    assert not (parent / 'final').exists()
    expected_policy = {
        'normalization': 'fp32', 'accumulation': 'fp64', 'statistics': 'normalized_by_rows',
        'solve': 'fp64_cholesky', 'chunk_rows': 8192, 'state_dtype': 'fp32',
        'regularization_objective_unchanged': True,
    }
    assert config.get('ridge_fit_policy') == expected_policy
    assert set(config) == set(parent_config := read(parent / 'config.json'))
    assert parent_config['rank'] == iteration.get('old_rank') == 64
    assert config['rank'] == iteration.get('new_rank') == 128
    assert parent_config['lr'] == config['lr'] == iteration.get('lr_unchanged') == 7.5e-6
    for name, value in parent_config.items():
        if name not in {'rank', 'excluded_identities'}:
            assert config[name] == value, name
    assert config['excluded_identities']['sha256'] == parent_config['excluded_identities']['sha256']
    assert Path(config['excluded_identities']['path']).parent.name == 'src-v8'
    assert config['source_code_sha256'] == parent_config['source_code_sha256']
    source_root = Path(config['excluded_identities']['path']).parent
    source_manifest = read(source_root / 'deployment-manifest.json')
    assert source_manifest['version'] == 'src-v8'
    for name, expected in config['source_code_sha256'].items():
        assert source_manifest['files'][f'research/router/research/real_kv_transfer/{name}'] == expected
    parent_iteration = read(parent / 'iteration.json')
    assert iteration.get('parent_prefill_source_sha256') == parent_iteration.get('parent_prefill_source_sha256')
    assert iteration.get('changed_source_modules') == []
    assert iteration.get('scientific_change') == 'residual rank 64 to 128; all other protocol fields unchanged'
    assert iteration.get('training_initialization') == 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints'
    assert iteration.get('inherited_stages') == []
    assert iteration.get('new_stages') == ['smoke', 'train', 'development', 'final']
    assert iteration.get('final_has_not_run') is True
    parent_audit_path = root.parent / 'independent-development-validation-v7.json'
    parent_audit = read(parent_audit_path)
    assert sha(parent_audit_path) == 'be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9'
    assert parent_audit['protocol_valid'] and not parent_audit['driver_accepted'] and not parent_audit['scientific_acceptance_passed']
    assert parent_audit['artifact_sha256']['validator'] == '52a993b85f0f3f839f7e1b112be694d64067e661c3041977f0df6b93fdb6a0b3'
    assert sha(source_root / 'validate_results.py') == '52a993b85f0f3f839f7e1b112be694d64067e661c3041977f0df6b93fdb6a0b3'
    assert iteration.get('parent_independent_audit_sha256') == sha(parent_audit_path)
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
    assert iteration.get('parent_ridge_diagnostic_independent_audit_sha256') == sha(audit_path)
    for field, path in diagnostic_paths.items():
        parent_field = 'parent_' + field
        assert iteration.get(parent_field) == sha(path), parent_field
        assert ridge_audit['artifact_sha256'].get(audit_names[field]) == sha(path), field
    assert read(diagnostic_paths['ridge_diagnostic_done_sha256'])['result_sha256'] == sha(diagnostic_paths['ridge_diagnostic_result_sha256'])
    assert read(diagnostic_paths['ridge_diagnostic_supervisor_sha256']).get('status') == 'complete'
    assert read(diagnostic_paths['ridge_diagnostic_supervisor_sha256']).get('exit_code') == 0
    assert read(diagnostic_paths['ridge_diagnostic_exit_sha256']).get('exit_code') == 0
    for field in ('ridge_diagnostic_independent_audit_sha256', 'ridge_diagnostic_result_sha256',
                  'ridge_diagnostic_done_sha256', 'ridge_diagnostic_supervisor_sha256',
                  'ridge_diagnostic_exit_sha256'):
        assert iteration.get('parent_' + field) == parent_iteration.get('parent_' + field), field
    parent_hashes, new_hashes = read(parent / 'data/hashes.json'), read(root / 'data/hashes.json')
    assert iteration.get('parent_data_hashes') == parent_hashes
    assert iteration.get('new_data_hashes') == new_hashes == parent_hashes
    assert iteration.get('evaluation_data_byte_identical') == ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json']
    assert iteration.get('new_config_sha256') == sha(root / 'config.json')
    assert iteration.get('new_prepare_done_sha256') == sha(root / 'prepare/DONE.json')
    for name in ('train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json'):
        assert sha(root / 'data' / name) == new_hashes[name] == sha(parent / 'data' / name)
    training = read(root / 'data/train.json')
    assert training == read(parent / 'data/train.json')
    assert len(training) == 512 and len({row['base_id'] for row in training}) == 128
    assert prepared['config_sha256'] == sha(root / 'config.json')
    assert prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json')
    assert prepared['excluded_identities_sha256'] == sha(args.excluded)
    assert prepared['parent_config_sha256'] == sha(parent / 'config.json')
    assert prepared['parent_independent_audit_sha256'] == sha(parent_audit_path)
    assert prepared['old_rank'] == 64 and prepared['new_rank'] == 128
    assert prepared['lr_unchanged'] == 7.5e-6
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
            match = re.search(r'What color is the (\w+) box\?', case['suffix'])
            assert match is not None, 'malformed question'
            name = match.group(1)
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
            match = re.search(r'What color is the (\w+) box\?', question['suffix'])
            assert match is not None, 'malformed question'
            name = match.group(1)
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
    precision_paths = {
        'independent_audit': root.parent / 'precision-diagnostic-v2-independent-validation-v1.json',
        'result': root.parent / 'precision-diagnostic-v2/result.json',
        'done': root.parent / 'precision-diagnostic-v2/DONE.json',
        'rows': root.parent / 'precision-diagnostic-v2/rows.jsonl',
        'exit': root.parent / 'precision-diagnostic-v2-exit.json',
        'supervisor': root.parent / 'precision-diagnostic-v2-supervisor.json',
        'token_audit': root.parent / 'precision-diagnostic-v2-token-audit-v1.json',
    }
    precision_hashes = {name: sha(path) for name, path in precision_paths.items()}
    assert precision_hashes == iteration['parent_precision_diagnostic_sha256']
    assert precision_hashes['independent_audit'] == '043ee147b28961badc23077f273c26d157fe03bac9e0bf486c31bef9c14024fc'
    assert precision_hashes['token_audit'] == 'ded665ff91615a9bac9025c20e189e05e22aa01204757799a7266f4e553e6a3e'
    precision_audit = read(precision_paths['independent_audit'])
    assert precision_audit['validation_passed'] is True
    candidates = precision_audit['diagnostic_gates']['precision_candidates']
    assert all(not row['8192']['primary_accuracy_at_least_95pct'] for row in candidates.values())
    assert all(not row['8192']['wrong_source_overall_at_least_90pct'] for row in candidates.values())
    assert all(not row['8192']['wrong_source_changed_at_least_90pct'] and
               not row['8192']['wrong_source_unchanged_at_least_90pct']
               for row in candidates.values())
    assert not any(all(row[length]['primary_accuracy_at_least_95pct'] and
                       row[length]['wrong_source_overall_at_least_90pct']
                       for length in ('1024', '8192')) for row in candidates.values())
    token_audit = read(precision_paths['token_audit'])
    assert token_audit['valid'] is True and token_audit['cuda_initialized'] is False
    assert token_audit['models_or_checkpoints_loaded'] is False
    assert iteration['parent_precision_diagnostic_non_rescue'] is True
    assert prepared['parent_precision_diagnostic_sha256'] == precision_hashes
    assert prepared['parent_precision_diagnostic_non_rescue'] is True
    result = {'schema_version': 'scale72-rank128-preparation-validation/v1',
              'validation_passed': True, 'gpu_used': False, 'rows_per_split': counts,
              'frozen_identities': len(owners), 'historical_exclusions': len(excluded),
              'target_token_ranges': lengths, 'config_sha256': sha(root / 'config.json'),
              'iteration_sha256': sha(root / 'iteration.json'),
              'evaluation_data_byte_identical': True,
              'original_training_rows_retained': 512,
              'derived_counterfactual_cases': len(derived),
              'total_training_contexts': len(training) + len(derived),
              'questions_per_update': 16, 'supervised_tokens_per_update': 32,
              'derived_counterfactual_sha256': sha(derived_path),
              'parent_config_sha256': sha(parent / 'config.json'),
              'parent_independent_audit_sha256': sha(parent_audit_path),
              'parent_rank': parent_config['rank'], 'new_rank': config['rank'],
              'lr_unchanged': config['lr'],
              'parent_precision_diagnostic_sha256': precision_hashes,
              'parent_precision_diagnostic_non_rescue': True,
              'runtime_repair': repair,
              'parent_ridge_diagnostic_independent_audit_sha256': sha(audit_path),
              'parent_ridge_diagnostic_result_sha256': sha(diagnostic_paths['ridge_diagnostic_result_sha256']),
              'parent_ridge_diagnostic_done_sha256': sha(diagnostic_paths['ridge_diagnostic_done_sha256']),
              'parent_ridge_diagnostic_supervisor_sha256': sha(diagnostic_paths['ridge_diagnostic_supervisor_sha256']),
              'parent_ridge_diagnostic_exit_sha256': sha(diagnostic_paths['ridge_diagnostic_exit_sha256']),
              'audit_script_sha256': sha(Path(__file__))}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
