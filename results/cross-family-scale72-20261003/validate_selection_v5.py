"""Read-only independent raw checkpoint-selection audit for paired scale72 campaigns."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'remote-evidence'
STRICT_PATH = HERE / 'validate_results_v11.py'
FACT = re.compile(r'The (\w+) box is (\w+)\.')
QUESTION = re.compile(r'What color is the (\w+) box\?')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_strict():
    spec = importlib.util.spec_from_file_location('scale72_selection_contract', STRICT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strict = load_strict()


def finite_nonnegative(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def expected_questions(cases: list[dict]) -> list[dict]:
    result = []
    for case in cases:
        facts = FACT.findall(case['prefix'])
        wrong = dict(FACT.findall(case['wrong_prefix']))
        assert len(facts) == len(wrong) == 8 and len({name for name, _ in facts}) == 8
        for index, (name, answer) in enumerate(facts):
            assert QUESTION.search(case['suffix'])
            result.append({
                'id': f"{case['id']}-q{index}", 'case_id': case['id'], 'bucket': case['bucket'],
                'answer': answer, 'wrong_answer': wrong[name],
                'source_tokens': case['source_tokens'],
                'target_prefix_tokens': case['target_prefix_tokens'],
            })
    return result


def _verify_raw_rows(rows: list[dict], questions: list[dict], *, candidate: dict) -> tuple[int, float]:
    assert len(rows) == len(questions) == 512
    for row, expected in zip(rows, questions, strict=True):
        assert row.get('schema_version') == 'cross-family-scale-eval/v1'
        assert row.get('arm') == 'mapped' and row.get('case') == expected['id']
        assert row.get('bucket') == expected['bucket']
        assert row.get('gold') == expected['answer']
        assert row.get('counterfactual_gold') == expected['wrong_answer']
        assert row.get('source_tokens') == expected['source_tokens']
        assert row.get('target_prefix_tokens') == row.get('prefix_cache_tokens') == expected['target_prefix_tokens']
        assert row.get('target_context_prefilled') is False
        assert row.get('target_input_tokens') == row.get('suffix_tokens')
        assert row.get('first_result_cache_tokens') == row['prefix_cache_tokens'] + row['target_input_tokens']
        assert row.get('final_cache_tokens') >= row['first_result_cache_tokens']
        assert row.get('target_forward_lengths', [])[0] == row['target_input_tokens']
        assert all(token == 1 for token in row['target_forward_lengths'][1:])
        assert row.get('finite_logits') is True
        assert finite_nonnegative(row.get('gold_first_token_nll'))
        assert all(finite_nonnegative(row.get(field)) for field in ('decode_ms', 'total_first_logit_ms'))
        assert isinstance(row.get('terminated'), bool)
        ids = row.get('generated_ids')
        assert isinstance(ids, list) and all(type(token) is int and token >= 0 for token in ids)
        assert row.get('generated_tokens') == ids and not any(token in {151643, 151645} for token in ids)
        assert row.get('correct') is (row['terminated'] and strict.contract.normalized(row['answer']) == strict.contract.normalized(row['gold']))
        assert row.get('counterfactual_correct') is (
            row['terminated'] and strict.contract.normalized(row['answer']) == strict.contract.normalized(row['counterfactual_gold'])
        )
    correct = sum(row['correct'] for row in rows)
    mean_nll = sum(row['gold_first_token_nll'] for row in rows) / len(rows)
    assert math.isclose(candidate['accuracy'], correct / len(rows), abs_tol=1e-12, rel_tol=1e-12)
    assert math.isclose(candidate['mean_gold_first_token_nll'], mean_nll, abs_tol=1e-12, rel_tol=1e-12)
    return correct, mean_nll


def validate(campaign: Path) -> dict:
    root = campaign.resolve()
    name = root.name
    assert name.startswith('campaign-v')
    config = strict.contract.read(root / 'config.json')
    iteration = strict.contract.read(root / 'iteration.json')
    train_done = strict.contract.read(root / 'train/DONE.json')
    selection = strict.contract.read(root / 'development/selection.json')

    # Frozen contract checks for the v7 one-factor lineage and training checkpoint schedule.
    strict._require_iteration(root, config)
    strict._require_training_checkpoints(train_done, config)
    raw_hashes = strict._require_selection_raw_rows(root, selection, train_done)
    strict._require_selection(selection, train_done)

    dev_cases = read(root / 'data/dev.json')
    train_cases = read(root / 'data/train.json')
    assert len(dev_cases) == 64 and len(train_cases) == 512
    assert Counter(case['bucket'] for case in dev_cases) == Counter({128: 16, 256: 16, 512: 16, 1024: 16})
    assert len({case['base_id'] for case in dev_cases}) == 16
    assert all(sum(case['base_id'] == base for case in dev_cases) == 4
               for base in {case['base_id'] for case in dev_cases})

    excluded = set(read(HERE / 'historical-excluded-identities.json'))
    assert len(excluded) == 1004
    train_identities = set()
    dev_identities = set()
    for case in train_cases:
        for field, identity_field in (('prefix', 'original_identity'), ('wrong_prefix', 'wrong_identity')):
            observed = strict.identity_hash(case[field])
            assert observed == case[identity_field] and observed not in excluded
            train_identities.add(observed)
    for case in dev_cases:
        for field, identity_field in (('prefix', 'original_identity'), ('wrong_prefix', 'wrong_identity')):
            observed = strict.identity_hash(case[field])
            assert observed == case[identity_field] and observed not in excluded
            dev_identities.add(observed)
    assert train_identities.isdisjoint(dev_identities)

    questions = expected_questions(dev_cases)
    assert len(questions) == 512 and len({question['id'] for question in questions}) == 512
    candidates = []
    for candidate in selection['candidates']:
        step = candidate['step']
        stem = f'selection-step-{step:05d}'
        rows_path = root / 'development' / f'{stem}.jsonl'
        summary_path = root / 'development' / f'{stem}.summary.json'
        rows = jsonl(rows_path)
        correct, mean_nll = _verify_raw_rows(rows, questions, candidate=candidate)
        summary = read(summary_path)
        mapped = summary['arms']['mapped']
        assert summary['validation_errors'] == candidate['validation_errors'] == []
        assert mapped['count'] == len(rows) and mapped['correct'] == correct
        assert math.isclose(mapped['accuracy'], candidate['accuracy'], abs_tol=1e-12, rel_tol=1e-12)
        assert math.isclose(mapped['mean_gold_first_token_nll'], mean_nll, abs_tol=1e-12, rel_tol=1e-12)
        candidates.append({
            'step': step, 'checkpoint_sha256': candidate['checkpoint_sha256'], 'correct': correct,
            'count': len(rows), 'accuracy': correct / len(rows),
            'mean_gold_first_token_nll': mean_nll,
        })

    source_version = strict._iteration_source_version(iteration)
    manifest_path = HERE / f'deployment-manifest-{source_version.removeprefix("src-")}.json'
    manifest = read(manifest_path)
    assert manifest['version'] == source_version
    for source_file, expected in config['source_code_sha256'].items():
        assert manifest['files'][f'research/router/research/real_kv_transfer/{source_file}'] == expected
    selected = next(item for item in candidates if item['step'] == selection['step'])
    assert selected['checkpoint_sha256'] == selection['checkpoint_sha256']

    artifact_paths = {
        'config': root / 'config.json', 'iteration': root / 'iteration.json',
        'train_done': root / 'train/DONE.json', 'dev_data': root / 'data/dev.json',
        'selection': root / 'development/selection.json',
        f'deployment_manifest_{source_version}': manifest_path,
    }
    artifact_paths.update({name: root / 'development' / name for name in raw_hashes})
    return {
        'schema_version': 'independent-scale72-selection-validation/v1',
        'campaign': name, 'validation_passed': True,
        'scope': 'completed short-context checkpoint-selection raw products, frozen development question and identity provenance, candidate summaries, train-manifest, and deployment-source bindings only.',
        'artifact_sha256': {label: sha(path) for label, path in artifact_paths.items()},
        'verifier_sha256': {'strict_validate_results': sha(STRICT_PATH), 'validate_selection_v5': sha(Path(__file__))},
        'checks': {
            'selection_steps': list(strict._checkpoint_steps(config)),
            'all_candidate_raw_rows_complete_and_finite': True,
            'candidate_summaries_recomputed': True,
            'frozen_dev_cases': len(dev_cases), 'expanded_dev_questions': len(questions),
            'raw_rows_per_candidate': 512, 'dev_train_identity_disjoint': True,
            'historical_exclusion_clear': True,
            'selected_against_train_done_checkpoint_manifest': True,
            'deployment_manifest_source_hashes_bound': True,
            'selection_rule': selection['rule'],
        },
        'candidates': candidates,
        'selected': selected,
        'limitations': [
            'This is short 128–1024 reference FP32 selection evidence only; it does not establish long-context optimized BF16 mapped quality.',
            'This does not evaluate paired-development acceptance gates, control arms, dense/sparse parity, final quality, latency, or throughput.',
            'Checkpoint payloads were not loaded or rehashed; checkpoint digests are bound to train/DONE only.',
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = validate(args.campaign)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'campaign': result['campaign'], 'validation_passed': True,
                      'audit_sha256': sha(args.output)}))


if __name__ == '__main__':
    main()
