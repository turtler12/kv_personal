"""Deterministic, shared held-out subsets; never truncate a test question."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from dense_latent_replication.runtime import source_ids
from dense_latent_replication.train import read_rows, sha256, validate_data, write_json

TASKS = ('arc_challenge', 'mmlu_redux', 'medqa', 'openbookqa')
PROMPT_PROTOCOL = 'qwen3-hybrid-canonical-chat-wire-v1'


def dump_rows(path, rows):
    path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))


def sample_rows(rows, count, tokenizer, max_tokens, seed):
    eligible, exclusions = [], []
    for row in rows:
        if not row.get('benchmark_labels', {}).get('single_choice_scorable', True):
            exclusions.append({'id': row['id'], 'reason': 'ambiguous-benchmark-gold'})
            continue
        tokens = source_ids(tokenizer, row['question'])
        if len(tokens) > max_tokens:
            exclusions.append({'id': row['id'], 'reason': 'question-over-token-cap',
                               'tokens': len(tokens)})
            continue
        eligible.append(row)
    # Sort before shuffling, so file row order cannot change the sample silently.
    eligible.sort(key=lambda row: row['id'])
    random.Random(seed).shuffle(eligible)
    if len(eligible) < count:
        raise ValueError(f'only {len(eligible)} eligible rows for requested {count}')
    return eligible[:count], exclusions, len(eligible)


def prepare(data, output, tokenizer, *, phase1_rows=128, phase2_rows=64,
            eval_per_task=32, seed=20261008, phase1_cap=256,
            phase2_cap=256, eval_cap=512):
    inputs = validate_data(data, engineering=False)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(phase1_rows=phase1_rows, phase2_rows=phase2_rows,
                  eval_per_task=eval_per_task, seed=seed, phase1_cap=phase1_cap,
                  phase2_cap=phase2_cap, eval_cap=eval_cap)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing['config'] != config or existing['upstream_hashes'] != inputs:
            raise ValueError('sample configuration or upstream data changed')
        for name, digest in existing['files'].items():
            if sha256(output / name) != digest:
                raise ValueError('sample file bytes changed: ' + name)
        return existing
    rng = random.Random(seed)
    rows1 = read_rows(data / 'phase1/train.jsonl')
    rng.shuffle(rows1)
    rows1 = rows1[:phase1_rows]
    rows2 = [row for row in read_rows(data / 'phase2/train.jsonl') if row['task'] in TASKS]
    rows2, excluded2, eligible2 = sample_rows(rows2, phase2_rows, tokenizer, phase2_cap, seed)
    test, exclusions, eligible = [], [], {}
    for index, task in enumerate(TASKS):
        selected, skipped, pool = sample_rows(read_rows(data / f'eval/{task}.jsonl'),
            eval_per_task, tokenizer, eval_cap, seed + index)
        test.extend(selected)
        exclusions.extend(skipped)
        eligible[task] = pool
    if {row['id'] for row in rows2} & {row['id'] for row in test}:
        raise ValueError('training/test ID overlap')
    if {row['question'].strip() for row in rows2} & {row['question'].strip() for row in test}:
        raise ValueError('training/test exact question overlap')
    for name, rows in [('phase1.jsonl', rows1), ('phase2.jsonl', rows2), ('eval.jsonl', test),
                       ('exclusions.jsonl', exclusions), ('phase2-exclusions.jsonl', excluded2)]:
        dump_rows(output / name, rows)
    manifest = dict(schema='dense-ladder-sample.v1', study_type='pilot', config=config,
        prompt_protocol=PROMPT_PROTOCOL, upstream_hashes=inputs,
        files={name: sha256(output / name) for name in
               ['phase1.jsonl', 'phase2.jsonl', 'eval.jsonl', 'exclusions.jsonl',
                'phase2-exclusions.jsonl']},
        eligible_test_counts=eligible, eligible_phase2_count=eligible2,
        evaluation='deterministic short-context subset; forced-choice accuracy; four MC tasks',
        caveat='Not the complete benchmark. Base models use the same chat wire to isolate weight changes.')
    write_json(manifest_path, manifest)
    return manifest


def row_key(row):
    return hashlib.sha256(row['id'].encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--models', required=True, type=Path)
    p.add_argument('--eval-per-task', type=int, default=32)
    args = p.parse_args()
    from transformers import AutoTokenizer
    from .registry import NODES
    models = json.loads(args.models.read_text())
    tokenizer = AutoTokenizer.from_pretrained(models[NODES['H0.6'].model_id]['path'],
                                             local_files_only=True, trust_remote_code=False)
    prepare(args.data, args.output, tokenizer, eval_per_task=args.eval_per_task)


if __name__ == '__main__':
    main()
