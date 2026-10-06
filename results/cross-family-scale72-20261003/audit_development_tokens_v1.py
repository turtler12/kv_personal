"""Read-only CPU tokenization audit of the frozen 72B development prefixes."""
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    root = Path(sys.argv[1])
    script_sha256 = sys.argv[2]
    config = json.loads((root / 'config.json').read_text())
    path = root / 'development/paired-cases.json'
    cases = json.loads(path.read_text())
    from transformers import AutoTokenizer
    import torch
    assert not torch.cuda.is_initialized()
    source, target = [AutoTokenizer.from_pretrained(config[key], local_files_only=True)
                      for key in ('source', 'target')]
    audited = {}
    stale = []
    for case in cases:
        def encode(tokenizer, field):
            return tokenizer.encode(case[field], add_special_tokens=False)
        src, wrong_src = encode(source, 'prefix'), encode(source, 'wrong_prefix')
        tgt, wrong_tgt = encode(target, 'prefix'), encode(target, 'wrong_prefix')
        suffix, answer = encode(target, 'suffix'), encode(target, 'answer')
        assert len(src) == len(wrong_src) and len(tgt) == len(wrong_tgt)
        assert tgt + suffix == target.encode(case['prefix'] + case['suffix'], add_special_tokens=False)
        assert wrong_tgt + suffix == target.encode(case['wrong_prefix'] + case['suffix'], add_special_tokens=False)
        assert suffix + answer == target.encode(case['suffix'] + case['answer'], add_special_tokens=False)
        assert len(answer) == 1
        assert case['bucket'] <= len(tgt) < case['bucket'] + 12
        assert case['id'] not in audited
        audited[case['id']] = {
            'source_tokens': len(src), 'target_prefix_tokens': len(tgt),
            'suffix_tokens': len(suffix), 'answer_tokens': len(answer),
            'answer_ids': answer,
            'source_token_hash': token_hash(src), 'target_token_hash': token_hash(tgt),
            'wrong_source_token_hash': token_hash(wrong_src),
            'wrong_target_token_hash': token_hash(wrong_tgt),
            'suffix_token_hash': token_hash(suffix),
        }
        if case['source_tokens'] != len(src):
            stale.append(case['id'])
        assert case['target_prefix_tokens'] == len(tgt)
    assert len(audited) == 256 and not torch.cuda.is_initialized()
    print(json.dumps({
        'schema_version': 'scale72-development-tokenizer-audit/v1',
        'campaign': root.name, 'cpu_only': True, 'validation_passed': True,
        'script_sha256': script_sha256, 'cases_sha256': sha(path),
        'config_sha256': sha(root / 'config.json'),
        'models': {key: {'path': config[key], 'config_sha256': sha(Path(config[key]) / 'config.json'),
                         'tokenizer_sha256': sha(Path(config[key]) / 'tokenizer.json')}
                   for key in ('source', 'target')},
        'case_count': len(audited), 'cases': audited,
        'stale_case_source_metadata_ids': stale,
        'scope': 'Actual tokenization of immutable development texts; original case metadata unchanged.',
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
