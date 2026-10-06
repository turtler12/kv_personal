"""CPU-only independent decode audit for completed V13 generated-token rows."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path


ROOT = Path('/home/ubuntu/cross-family-scale72-20261003')
ARMS = ('native', 'dense', 'sparse', 'split_native', 'wrong_source', 'wrong_native',
        'source_zero', 'target_zero', 'no_context')
PRIMARY_ARMS = {'native', 'dense', 'sparse'}
EXPECTED_ARM_COUNTS = Counter({
    'native': 3, 'dense': 3, 'sparse': 3, 'split_native': 1, 'wrong_source': 1,
    'wrong_native': 1, 'source_zero': 1, 'target_zero': 1, 'no_context': 1,
})


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write(path: Path, value: object) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def normalized(value: str) -> str:
    return value.casefold().strip().strip('. !\n')


def eos_ids(generation_config: dict) -> set[int]:
    value = generation_config.get('eos_token_id')
    values = [value] if isinstance(value, int) and not isinstance(value, bool) else value
    assert isinstance(values, list) and values
    assert all(isinstance(item, int) and not isinstance(item, bool) and item >= 0
               for item in values)
    return set(values)


def completed_status(root: Path) -> tuple[str, dict]:
    supervisor = read(root / 'campaign-v13-supervisor.json')
    status = supervisor.get('status')
    assert status in {'development_rejected', 'complete'}, (
        'GPU campaign must finish or reject development before decode audit')
    completed = supervisor.get('completed')
    assert isinstance(completed, list)
    expected_stages = (
        ['smoke', 'train', 'development', 'final']
        if status == 'complete' else ['smoke', 'train', 'development']
    )
    assert [item.get('stage') for item in completed] == expected_stages
    assert [item.get('execution') for item in completed] == (
        ['inherited', 'inherited', 'new', 'new'] if status == 'complete'
        else ['inherited', 'inherited', 'new'])
    assert [item.get('exit_code') for item in completed] == (
        [0, 0, 0, 0] if status == 'complete' else [0, 0, 2]
    )
    development_exit = read(root / 'campaign-v13-development-exit.json')
    assert development_exit == completed[2]
    if status == 'complete':
        assert read(root / 'campaign-v13-final-exit.json') == completed[3]
    return status, supervisor


def audit_rows(tokenizer, *, rows_path: Path, cases_path: Path, expected_stage: str,
               checkpoint_sha256: str, terminal_ids: set[int]) -> dict:
    rows, cases = jsonl(rows_path), read(cases_path)
    assert len(rows) == 3840 and isinstance(cases, list) and len(cases) == 256
    case_by_id = {case['id']: case for case in cases}
    assert len(case_by_id) == 256
    grouped: dict[str, list[dict]] = {case_id: [] for case_id in case_by_id}
    terminated_count = correct_count = counterfactual_count = 0
    answer_hash = hashlib.sha256()
    for index, row in enumerate(rows):
        case_id = row.get('case')
        assert case_id in case_by_id, (index, case_id)
        case = case_by_id[case_id]
        grouped[case_id].append(row)
        assert row.get('experiment_stage') == expected_stage
        assert row.get('checkpoint_sha256') == checkpoint_sha256
        assert row.get('gold') == case['answer']
        assert row.get('counterfactual_gold') == case['wrong_answer']
        ids = row.get('generated_ids')
        assert isinstance(ids, list) and all(
            isinstance(token, int) and not isinstance(token, bool) and token >= 0 for token in ids
        )
        assert row.get('generated_tokens') == ids
        assert not terminal_ids.intersection(ids), 'terminal EOS ID retained in generated_ids'
        terminated = row.get('terminated')
        assert isinstance(terminated, bool)
        if terminated:
            assert len(ids) < 8
            decode_forwards = len(ids)
            terminated_count += 1
        else:
            assert len(ids) == 8
            decode_forwards = 7
        forwards = row.get('target_forward_lengths')
        base_forwards = 2 if row.get('arm') == 'split_native' else 1
        assert isinstance(forwards, list) and len(forwards) == base_forwards + decode_forwards
        assert all(isinstance(length, int) and not isinstance(length, bool) and length > 0
                   for length in forwards)
        assert all(length == 1 for length in forwards[base_forwards:])
        first_cache = row.get('first_result_cache_tokens')
        final_cache = row.get('final_cache_tokens')
        assert isinstance(first_cache, int) and not isinstance(first_cache, bool)
        assert isinstance(final_cache, int) and not isinstance(final_cache, bool)
        assert final_cache == first_cache + decode_forwards
        decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
        assert row.get('answer') == decoded
        expected_correct = terminated and normalized(decoded) == normalized(case['answer'])
        expected_counterfactual = terminated and normalized(decoded) == normalized(case['wrong_answer'])
        assert row.get('correct') is expected_correct
        assert row.get('counterfactual_correct') is expected_counterfactual
        correct_count += int(expected_correct)
        counterfactual_count += int(expected_counterfactual)
        answer_hash.update(json.dumps(
            [case_id, row.get('arm'), row.get('repeat'), ids, decoded, terminated],
            separators=(',', ':'), ensure_ascii=False,
        ).encode())
    for case_id, case_rows in grouped.items():
        assert len(case_rows) == 15, case_id
        assert Counter(row['arm'] for row in case_rows) == EXPECTED_ARM_COUNTS
        for row in case_rows:
            repeat = row.get('repeat')
            assert type(repeat) is int
            assert repeat in ({0, 1, 2} if row['arm'] in PRIMARY_ARMS else {0})
    return {
        'rows': len(rows), 'cases': len(cases), 'rows_per_case': 15,
        'terminated_rows': terminated_count, 'correct_rows': correct_count,
        'counterfactual_correct_rows': counterfactual_count,
        'decoded_row_sequence_sha256': answer_hash.hexdigest(),
        'rows_sha256': digest(rows_path), 'cases_sha256': digest(cases_path),
        'all_answers_redecoded_exactly': True,
        'all_correctness_recomputed': True,
        'no_terminal_eos_ids_retained': True,
        'termination_trace_geometry_valid': True,
    }


def audit_selection_products(tokenizer, *, development: Path, selection: dict,
                             terminal_ids: set[int]) -> dict:
    candidates = selection.get('candidates')
    assert isinstance(candidates, list) and len(candidates) == 9
    assert [candidate.get('step') for candidate in candidates] == list(range(0, 1025, 128))
    artifacts, decoded = {}, 0
    sequence = hashlib.sha256()
    for candidate in candidates:
        step = candidate['step']
        stem = f'selection-step-{step:05d}'
        rows_path = development / f'{stem}.jsonl'
        summary_path = development / f'{stem}.summary.json'
        rows = jsonl(rows_path)
        assert len(rows) == 512 and len({row.get('case') for row in rows}) == 512
        for row in rows:
            assert row.get('arm') == 'mapped'
            ids = row.get('generated_ids')
            assert isinstance(ids, list) and all(
                isinstance(token, int) and not isinstance(token, bool) and token >= 0
                for token in ids
            )
            assert row.get('generated_tokens') == ids
            assert not terminal_ids.intersection(ids)
            terminated = row.get('terminated')
            assert isinstance(terminated, bool)
            decode_forwards = len(ids) if terminated else 7
            assert (len(ids) < 8 if terminated else len(ids) == 8)
            forwards = row.get('target_forward_lengths')
            assert isinstance(forwards, list) and len(forwards) == 1 + decode_forwards
            assert all(type(length) is int and length > 0 for length in forwards)
            assert all(length == 1 for length in forwards[1:])
            first_cache, final_cache = (
                row.get('first_result_cache_tokens'), row.get('final_cache_tokens'))
            assert type(first_cache) is int
            assert type(final_cache) is int
            assert final_cache == first_cache + decode_forwards
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            assert row.get('answer') == answer
            assert row.get('correct') is (
                terminated and normalized(answer) == normalized(row['gold']))
            assert row.get('counterfactual_correct') is (
                terminated and normalized(answer) == normalized(row['counterfactual_gold']))
            sequence.update(json.dumps(
                [step, row['case'], ids, answer, terminated], separators=(',', ':'),
                ensure_ascii=False,
            ).encode())
            decoded += 1
        artifacts[rows_path.name] = digest(rows_path)
        artifacts[summary_path.name] = digest(summary_path)
    return {
        'checkpoints': len(candidates), 'rows_per_checkpoint': 512,
        'total_rows': decoded, 'artifact_sha256': artifacts,
        'decoded_row_sequence_sha256': sequence.hexdigest(),
        'all_answers_redecoded_exactly': True,
        'all_correctness_recomputed': True,
        'no_terminal_eos_ids_retained': True,
        'termination_trace_geometry_valid': True,
    }


def model_bindings(root: Path, config: dict) -> tuple[Path, dict, set[int]]:
    public_path = root / 'public-model-manifest.json'
    public = read(public_path)
    staging_path = root / 'staging-DONE.json'
    assert read(staging_path)['models'] == public
    target = Path(config['target'])
    assert public['target']['path'] == str(target)
    public_files = {item['file']: item['sha256'] for item in public['target']['files']}
    bindings = {}
    required = ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                'generation_config.json')
    optional = ('special_tokens_map.json',)
    for name in (*required, *(name for name in optional if name in public_files)):
        actual = digest(target / name)
        assert actual == public_files[name]
        bindings[name] = actual
    assert bindings['config.json'] == config['model_config_sha256']['target']
    return target, {
        'public_model_manifest_sha256': digest(public_path),
        'staging_done_sha256': digest(staging_path),
        'target_path': str(target),
        'target_files_sha256': bindings,
    }, eos_ids(read(target / 'generation_config.json'))


def audit_completed_campaign(root: Path, tokenizer) -> dict:
    status, supervisor = completed_status(root)
    campaign = root / 'campaign-v13'
    adoption_path, proof_path = campaign / 'adoption.json', campaign / 'adoption-proof.json'
    adoption, proof = read(adoption_path), read(proof_path)
    assert adoption.get('campaign') == 'campaign-v13'
    assert adoption.get('parent_campaign') == 'campaign-v11'
    assert adoption.get('no_training_rerun') is True
    assert adoption.get('scientific_evaluation_gates_unchanged') is True
    assert proof.get('schema_version') == 'scale72-adopted-training-proof/v1'
    assert proof.get('validation_passed') is True and proof.get('cpu_only') is True
    assert proof.get('campaign') == 'campaign-v13'
    assert proof.get('checkpoint_sha256') == read(campaign / 'train/DONE.json')[
        'checkpoint_sha256']
    assert supervisor.get('adoption_sha256') == digest(adoption_path)
    assert supervisor.get('adoption_proof_sha256') == digest(proof_path)
    for name, expected in adoption['inherited_artifacts'].items():
        path = campaign / name
        assert path.exists() and digest(path) == expected, name
    config_path = campaign / 'config.json'
    config = read(config_path)
    target, bindings, terminal_ids = model_bindings(root, config)
    selection_path = campaign / 'development/selection.json'
    selection = read(selection_path)
    checkpoint_sha256 = selection['checkpoint_sha256']
    train_done_path = campaign / 'train/DONE.json'
    train_done = read(train_done_path)
    assert checkpoint_sha256 in train_done['checkpoint_sha256'].values()
    checkpoint_path = Path(selection['checkpoint'])
    assert checkpoint_path.parent == campaign / 'train/checkpoints'
    assert checkpoint_path.name in train_done['checkpoint_sha256']
    assert digest(checkpoint_path) == checkpoint_sha256
    development = campaign / 'development'
    verdict_name = 'REJECTED.json' if status == 'development_rejected' else 'ACCEPTED.json'
    verdict_path = development / verdict_name
    verdict = read(verdict_path)
    assert verdict['selection'] == selection
    assert verdict['accepted'] is (status == 'complete')
    selection_products = audit_selection_products(
        tokenizer, development=development, selection=selection, terminal_ids=terminal_ids)
    stages = {
        'development': audit_rows(
            tokenizer, rows_path=development / 'paired-rows.jsonl',
            cases_path=development / 'paired-cases.json', expected_stage='development',
            checkpoint_sha256=checkpoint_sha256, terminal_ids=terminal_ids,
        )
    }
    artifacts = {
        'config': digest(config_path), 'train_done': digest(train_done_path),
        'adoption': digest(adoption_path), 'adoption_proof': digest(proof_path),
        'selection': digest(selection_path), 'development_verdict': digest(verdict_path),
        'selected_checkpoint': checkpoint_sha256,
        'development_rows': digest(development / 'paired-rows.jsonl'),
        'development_cases': digest(development / 'paired-cases.json'),
        'supervisor': digest(root / 'campaign-v13-supervisor.json'),
        'development_exit': digest(root / 'campaign-v13-development-exit.json'),
    }
    if status == 'complete':
        final = campaign / 'final'
        final_done_path = final / 'DONE.json'
        final_done = read(final_done_path)
        assert read(campaign / 'DONE.json') == final_done
        assert final_done['selection'] == selection
        assert final_done['checkpoint_sha256'] == checkpoint_sha256
        final_cases = campaign / 'data/final.json'
        assert final_done['artifact_sha256'] == {
            'rows': digest(final / 'rows.jsonl'),
            'summary': digest(final / 'summary.json'),
            'cases': digest(final_cases),
        }
        stages['final'] = audit_rows(
            tokenizer, rows_path=final / 'rows.jsonl', cases_path=final_cases,
            expected_stage='fresh_final', checkpoint_sha256=checkpoint_sha256,
            terminal_ids=terminal_ids,
        )
        artifacts.update({
            'final_rows': digest(final / 'rows.jsonl'), 'final_cases': digest(final_cases),
            'final_done': digest(final_done_path), 'root_done': digest(campaign / 'DONE.json'),
        })
    else:
        assert not (campaign / 'final').exists() and verdict['final_has_not_run'] is True
    return {
        'schema_version': 'scale72-v13-generated-token-decode-audit/v1',
        'campaign': campaign.name, 'supervisor_status': status,
        'validation_passed': True, 'cpu_only': True,
        'checkpoint_sha256': checkpoint_sha256,
        'tokenizer': bindings, 'terminal_eos_ids': sorted(terminal_ids),
        'selection_products': selection_products,
        'stages': stages, 'artifact_sha256': artifacts,
        'target_tokenizer_loaded_local_files_only': True,
        'generated_ids_or_tensor_payloads_transferred': False,
        'eos_caveat': (
            'The producer omits the terminal EOS ID from generated_ids. This audit verifies the '
            'recorded termination flag and exact forward/cache trace geometry; it cannot recover '
            'the omitted terminal ID from stored rows.'),
        'target_path': str(target),
        'supervisor_status_bound': supervisor['status'],
        'inherited_v11_checkpoint_payloads_remain_on_original_host': True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / 'campaign-v13-generated-token-decode-audit-v1.json'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not output.exists()
    lock = (root / 'h100-campaign.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    completed_status(root)
    config = read(root / 'campaign-v13/config.json')
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch
    assert not torch.cuda.is_initialized()
    tokenizer = AutoTokenizer.from_pretrained(config['target'], local_files_only=True)
    result = audit_completed_campaign(root, tokenizer)
    assert not torch.cuda.is_initialized()
    result['script_sha256'] = digest(Path(__file__))
    write(output, result)
    print(json.dumps({'validation_passed': True, 'sha256': digest(output)}))


if __name__ == '__main__':
    main()
