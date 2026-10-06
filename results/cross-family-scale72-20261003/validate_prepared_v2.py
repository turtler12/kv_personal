"""CPU-only independent audit of the 128-base 72B training successor."""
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
    assert iteration['parent_campaign'] == 'campaign-v3'
    parent = root.parent / 'campaign-v3'
    assert not (parent / 'final').exists()
    assert sha(parent / 'development/REJECTED.json') == iteration['parent_verdict_sha256']
    for name in ('dev.json', 'test.json', 'warmup.json', 'final.json'):
        assert sha(root / 'data' / name) == sha(parent / 'data' / name)
    training = read(root / 'data/train.json')
    assert training[:256] == read(parent / 'data/train.json')
    assert len(training) == 512 and len({row['base_id'] for row in training[256:]}) == 64
    assert prepared['config_sha256'] == sha(root / 'config.json')
    assert prepared['data_hash_manifest_sha256'] == sha(root / 'data/hashes.json')
    assert prepared['excluded_identities_sha256'] == sha(args.excluded)
    for name, expected in read(root / 'data/hashes.json').items():
        assert sha(root / 'data' / name) == expected, name
    excluded = set(read(args.excluded))
    assert len(excluded) == 1004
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
    assert len(owners) == prepared['frozen_identity_count'] == 424
    assert not torch.cuda.is_initialized()
    result = {'validation_passed': True, 'gpu_used': False, 'rows_per_split': counts,
              'frozen_identities': len(owners), 'historical_exclusions': len(excluded),
              'target_token_ranges': lengths, 'config_sha256': sha(root / 'config.json'),
              'iteration_sha256': sha(root / 'iteration.json'),
              'evaluation_data_byte_identical': True,
              'original_training_rows_retained': 256,
              'audit_script_sha256': sha(Path(__file__))}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
