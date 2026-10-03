"""Freeze new original/swapped-fact-disjoint cases before speed tuning."""
from pathlib import Path
import hashlib
import json
import time
from transformers import AutoTokenizer
from router.research.real_kv_transfer.cross_family_scale_data import (
    add_filler, expand_questions, identity, token_hash, SYSTEM_PROMPT,
)
from router.research.real_kv_transfer.cross_family_prefill import make_cases

ROOT = Path('/home/ubuntu/cross-family-sparse-scale32-20261002')
PRIOR = Path('/home/ubuntu/cross-family-speed-20261002/final-cases.json')
OLD = Path('/home/ubuntu/cross-family-scale-20261001/campaign-32b-recovery-v1/32b-full-expandable-l6')
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
TARGET = '/home/ubuntu/cross-family-scale-20261001/models/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137'
ROOT.mkdir(exist_ok=True, parents=True)
if (ROOT / 'final-cases.json').exists():
    raise FileExistsError('frozen final manifest already exists')
source = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True, use_fast=True)
target = AutoTokenizer.from_pretrained(TARGET, local_files_only=True, use_fast=True)
excluded = set()
input_hashes = {}
for split in ['train', 'dev', 'test', 'warmup']:
    path = OLD / f'{split}-cases.json'
    input_hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    for case in json.loads(path.read_text()):
        excluded.update([identity(case['prefix']), identity(case['wrong_prefix'])])
input_hashes['prior_speed_final'] = hashlib.sha256(PRIOR.read_bytes()).hexdigest()
for case in json.loads(PRIOR.read_text()):
    excluded.update([identity(case['prefix']), identity(case['wrong_prefix'])])
additional = [Path('/home/ubuntu/cross-family-sparse-20261002/final-cases.json')]
additional.extend(Path('/home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full') / f'{split}-cases.json' for split in ['train', 'dev', 'test', 'warmup'])
for path in additional:
    input_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for case in json.loads(path.read_text()):
        excluded.update([identity(case['prefix']), identity(case['wrong_prefix'])])
reserved = set(excluded)
rows = []
accepted = 0
seed = 20261002320
buckets = (1024, 2048, 4096, 8192)
for attempt in range(1, 10001):
    if accepted == 64:
        break
    base = make_cases(target, seed + attempt, 1, 8, stable_history=True, system_prompt=SYSTEM_PROMPT)[0]
    ids = {identity(base['prefix']), identity(base['wrong_prefix'])}
    if len(ids) != 2 or ids & reserved:
        continue
    placement = accepted % 3
    variants = []
    for bucket in buckets:
        lo, hi = 0, bucket
        while lo < hi:
            mid = (lo + hi) // 2
            length = len(target.encode(add_filler(base['prefix'], mid, placement), add_special_tokens=False))
            if length < bucket:
                lo = mid + 1
            else:
                hi = mid
        prefix = add_filler(base['prefix'], lo, placement)
        wrong = add_filler(base['wrong_prefix'], lo, placement)
        si = source.encode(prefix, add_special_tokens=False)
        ti = target.encode(prefix, add_special_tokens=False)
        if not bucket <= len(ti) < bucket + 12:
            break
        if len(si) != len(source.encode(wrong, add_special_tokens=False)) or len(ti) != len(target.encode(wrong, add_special_tokens=False)):
            break
        case = {**base, 'id': f'sparse32-final-{seed}-{accepted:04d}-t{bucket}',
            'base_id': f'sparse32-final-{seed}-{accepted:04d}', 'bucket': bucket,
            'prefix': prefix, 'wrong_prefix': wrong, 'original_identity': identity(prefix),
            'wrong_identity': identity(wrong), 'source_tokens': len(si),
            'target_prefix_tokens': len(ti), 'source_token_hash': token_hash(si),
            'target_token_hash': token_hash(ti), 'filler_count': lo, 'filler_placement': placement}
        valid = True
        for question in expand_questions([case]):
            suffix = target.encode(question['suffix'], add_special_tokens=False)
            answer = target.encode(question['answer'], add_special_tokens=False)
            if ti + suffix != target.encode(prefix + question['suffix'], add_special_tokens=False) or suffix + answer != target.encode(question['suffix'] + question['answer'], add_special_tokens=False):
                valid = False
                break
        if not valid:
            break
        variants.append(case)
    if len(variants) != len(buckets):
        continue
    rows.extend(variants)
    reserved.update(ids)
    accepted += 1
    print(json.dumps({'accepted': accepted, 'attempt': attempt}), flush=True)
if accepted != 64:
    raise RuntimeError('could not generate 64 valid disjoint identities')
out = ROOT / 'final-cases.json'
with out.open('x') as f:
    json.dump(rows, f, indent=2)
with (ROOT / 'final-manifest.json').open('x') as f:
    json.dump({'time': time.time(), 'seed': seed, 'case_count': len(rows),
        'fact_set_count': accepted, 'buckets': buckets, 'excluded_fact_identities': len(excluded),
        'original_manifest_hashes': input_hashes, 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
        'scope': 'synthetic recall; checkpoint trained through1024; longer lengths are extrapolation'}, f, indent=2)
