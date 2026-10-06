"""Validate paired capture metadata without opening or moving tensor payloads."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root, parent):
    config = read(root / 'config.json')
    prepared = read(root / 'prepare/independent-tokenizer-audit.json')
    assert config['train_count'] == 128
    assert config['training_context_policy'] == {
        'contexts': ['original', 'counterfactual'], 'objective_reduction': 'mean',
        'questions_per_update': 16, 'ridge_contexts': 'both',
        'supervised_tokens_per_update': 32,
    }
    assert prepared['validation_passed'] is True and prepared['gpu_used'] is False
    assert prepared['config_sha256'] == sha(root / 'config.json')
    derived_path = root / 'prepare/derived-counterfactual-cases.json'
    assert prepared['derived_counterfactual_sha256'] == sha(derived_path)
    originals, derived = read(root / 'data/train.json'), read(derived_path)
    assert len(originals) == len(derived) == 512
    assert read(root / 'data/hashes.json')['train.json'] == sha(root / 'data/train.json')
    contexts = read(root / 'train/paired-capture-contexts.json')
    manifest = read(root / 'train/capture-manifest.json')
    events = read(root / 'train/capture-events-extract.json')
    assert len(contexts) == len(manifest) == len(events) == 1024
    expected = []
    for index, (original, swapped) in enumerate(zip(originals, derived, strict=True)):
        assert swapped['prefix'] == original['wrong_prefix']
        for kind, case, suffix in [('original', original, ''), ('counterfactual', swapped, '-counterfactual')]:
            facts = sorted(re.findall(r'The (\w+) box is (\w+)\.', case['prefix']))
            assert len(facts) == len(dict(facts)) == 8
            identity = hashlib.sha256(json.dumps(facts).encode()).hexdigest()
            assert identity == case['original_identity']
            expected.append({
                'training_case_id': original['id'], 'case_id': case['id'],
                'context': kind, 'file': f'{index:04d}{suffix}.pt',
                'identity': identity, 'source_token_hash': case['source_token_hash'],
                'target_token_hash': case['target_token_hash'],
            })
    assert contexts == expected
    files = {row['file']: row for row in manifest}
    assert len(files) == 1024 and set(files) == {row['file'] for row in contexts}
    for row in manifest:
        assert re.fullmatch(r'[0-9a-f]{64}', row['sha256'])
        assert isinstance(row['bytes'], int) and row['bytes'] > 0
    for completed, (context, event) in enumerate(zip(contexts, events, strict=True), 1):
        assert event['stage'] == 'capture' and event['completed'] == completed and event['total'] == 1024
        assert all(event[key] == context[key] for key in ('file', 'case_id', 'context'))
    names = ['config.json', 'data/train.json', 'prepare/derived-counterfactual-cases.json',
             'prepare/independent-tokenizer-audit.json', 'train/capture-manifest.json',
             'train/paired-capture-contexts.json', 'train/capture-events-extract.json']
    result = {
        'schema_version': 'independent-scale72-capture-metadata-validation/v1',
        'campaign': root.name, 'validation_passed': True,
        'scope': 'Frozen cases, capture manifest, ordered context metadata and completed capture events only.',
        'counts': {'original_cases': 512, 'derived_cases': 512, 'contexts': 1024,
                   'manifest_entries': 1024, 'capture_events': 1024,
                   'declared_capture_bytes': sum(row['bytes'] for row in manifest)},
        'artifact_sha256': {name: sha(root / name) for name in names},
        'audit_script_sha256': sha(Path(__file__)),
        'limitations': [
            'Tensor payloads remain on the original host and were not independently loaded or rehashed in this audit.',
            'This does not validate training completion, checkpoint selection, quality or latency.',
        ],
    }
    if parent:
        assert sha(root / 'train/capture-manifest.json') == sha(parent / 'train/capture-manifest.json')
        assert sha(root / 'train/paired-capture-contexts.json') == sha(parent / 'train/paired-capture-contexts.json')
        result['byte_identical_capture_metadata_parent'] = parent.name
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.campaign, args.parent)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({'validation_passed': True, 'counts': result['counts'], 'audit_sha256': sha(args.output)}))


if __name__ == '__main__':
    main()
