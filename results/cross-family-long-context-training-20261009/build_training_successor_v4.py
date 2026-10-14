"""Assemble reviewed public source text and unchanged scientific commands for v4."""
from pathlib import Path
import ast
import hashlib
import json

HERE = Path(__file__).resolve().parent
DONOR_MANIFEST = '7062c5c45593e6e9374e31a9b8ed041cd6a2a0a3d3eafee768bfefd75aec3964'
CAPACITY_DONE = '5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b'
ADDITIONS = {
    'run_training_v8.py': 'd89a2c922fbe4f68988f3c61e2db20fdbb9978ff179b50bfef4d58ba00d6a374',
    'test_run_training_v8.py': '8ce038e22cddd6915fd9be27d312d79589de455611b4caec814dfa68f77d9146',
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def encode(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def write_once(path, value):
    with path.open('x') as stream:
        stream.write(encode(value))
    path.chmod(0o400)


def main():
    donor = json.loads((HERE / 'training-template-v7-deployment.json').read_text())
    assert donor['source_manifest_sha256'] == digest(donor['files']['source-manifest.json']) == DONOR_MANIFEST
    manifest = json.loads(donor['files']['source-manifest.json'])
    assert set(donor['files']) == set(manifest['files']) | {'source-manifest.json'}
    files = {name: text for name, text in donor['files'].items() if name != 'source-manifest.json'}
    for name, text in files.items():
        assert digest(text) == manifest['files'][name]
    for name, expected in ADDITIONS.items():
        assert name not in files
        text = (HERE / name).read_text()
        assert digest(text) == expected
        ast.parse(text, filename=name)
        files[name] = text
    manifest = {'version': 'training-template-v8', 'files': {name: digest(text) for name, text in sorted(files.items())}}
    files['source-manifest.json'] = encode(manifest)
    template_sha = digest(files['source-manifest.json'])
    payload = {**donor, 'namespace': 'training-template-v8', 'files': files, 'source_manifest_sha256': template_sha}
    old = (HERE / 'pending-training-deployment-config-v3.json').read_text()
    changed = old
    replacements = [
        ('pending-long-context-training-deployment/v3', 'pending-long-context-training-deployment/v4'),
        ('training-template-v7', 'training-template-v8'), ('training-src-v7', 'training-src-v8'),
        ('run_training_v7.py', 'run_training_v8.py'),
        ('mapper-training-supervisor-v3', 'mapper-training-supervisor-v4'),
        ('mapper-training-v3', 'mapper-training-v4'),
        ('mapper-training-launch-v3', 'mapper-training-launch-v4'),
        ('mapper-training-phases-v3', 'mapper-training-phases-v4'),
        (DONOR_MANIFEST, template_sha),
    ]
    for before, after in replacements:
        assert before in changed
        changed = changed.replace(before, after)
    config = json.loads(changed)
    config['capacity_done_sha256'] = CAPACITY_DONE
    # Prove all existing scientific commands/flags survived the namespace migration.
    restored = encode({k: v for k, v in config.items() if k != 'capacity_done_sha256'})
    for before, after in reversed(replacements):
        restored = restored.replace(after, before)
    assert json.loads(restored) == json.loads(old)
    assert len(config['phases']) == 10
    for field in ('selected-parent-v1/step-00512.pt', 'public-capacity-v9', 'preparation-v4', 'freshness-proof-v2'):
        assert changed.count(field) == old.count(field)
    write_once(HERE / 'training-template-v8-deployment.json', payload)
    write_once(HERE / 'pending-training-deployment-config-v4.json', config)
    print(encode({'template_manifest_sha256': template_sha,
                  'config_sha256': digest(encode(config)),
                  'preserved_donor_files': len(donor['files']) - 1,
                  'added_source_sha256': ADDITIONS,
                  'scientific_commands_unchanged_after_namespace_normalization': True}))


if __name__ == '__main__':
    main()
