"""Freeze public long-document train/dev/final inputs before model outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, MistralCommonBackend
from natural_data import UPSTREAM_DATASET, UPSTREAM_REVISION, build_natural_case_sets

SOURCE = '/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    target_path = json.loads((root / 'target-path.json').read_text())['path']
    target = MistralCommonBackend.from_pretrained(target_path, local_files_only=True)
    source = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    source_limit = AutoConfig.from_pretrained(SOURCE, local_files_only=True).max_position_embeddings
    rows = list(load_dataset(UPSTREAM_DATASET, split='train', revision=UPSTREAM_REVISION,
                            cache_dir=str(root / 'public-data')))
    manifest = dict(dataset=UPSTREAM_DATASET, revision=UPSTREAM_REVISION, time=time.time(),
                    tokenizer='MistralCommonBackend/native Tekken', files={}, availability={},
                    final_outcomes_seen=False, source_position_limit=source_limit,
                    truncation_policy='Reported head/tail retention; no padding; exact fits preferred',
                    scorer='Official LongBench-v2 answer extractor; custom evidence/query split framing',
                    source_code_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                        for name in ('prepare_natural.py', 'natural_data.py')})
    doc_sets = {}
    for split, count in [('train', 64), ('dev', 24), ('final', 64)]:
        bundle = build_natural_case_sets(rows, target, split=split, budgets=(16384, 32768),
                                        cases_per_budget=count, reserve=160,
                                        allow_truncation_fallback=True)
        cases = [case for group in bundle['cases_by_budget'].values() for case in group]
        for case in cases:
            case['source_plain_tokens'] = len(source.encode(case['prefix'], add_special_tokens=False))
            # Do not silently filter final cases after seeing their outcomes.
            if case['source_plain_tokens'] + 3 > source_limit:
                raise ValueError(f"source RoPE limit exceeded for {case['id']}")
        doc_sets[split] = {case['document_sha256'] for case in cases}
        filename = f'{split}.json'
        encoded = json.dumps(cases, ensure_ascii=False, indent=2).encode()
        (out / filename).write_bytes(encoded)
        manifest['files'][filename] = dict(sha256=hashlib.sha256(encoded).hexdigest(), cases=len(cases),
                                          distinct_documents=len(doc_sets[split]))
        manifest['availability'][split] = bundle['availability']
        print(json.dumps(dict(split=split, cases=len(cases), availability=bundle['availability'])), flush=True)
    assert not (doc_sets['train'] & doc_sets['dev'] or doc_sets['train'] & doc_sets['final']
                or doc_sets['dev'] & doc_sets['final'])
    manifest['document_splits_disjoint'] = True
    manifest['minimum_final_count_met'] = all(
        row['selected_documents'] >= 64 for row in manifest['availability']['final']['budgets'].values())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
