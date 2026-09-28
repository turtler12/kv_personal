"""Derive a longest-prefix training/dev stress subset without changing cache bytes."""
import hashlib
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for split in ('train', 'dev'):
    parent = root / f'mps-capture-qwen3-{split}-scale-v1'
    destination = root / f'mps-capture-qwen3-{split}-memory-probe-v1'
    destination.mkdir(exist_ok=False)
    cases = json.loads((parent / 'cases.json').read_text())
    index = json.loads((parent / 'index.json').read_text())
    by_id = {r['case_id']: r for r in index}
    selected = []
    for category in sorted({c.get('category', 'natural') for c in cases}):
        category_cases = [c for c in cases if c.get('category', 'natural') == category]
        category_cases.sort(key=lambda c: (-by_id[c['id']]['prefix_tokens'], c['id']))
        selected.extend(category_cases[:4 if category == 'natural' else 1])
    assert len(selected) == 8, [(c.get('category', 'natural'), c['id']) for c in selected]
    selected_ids = {c['id'] for c in selected}
    selected_rows = [r for r in index if r['case_id'] in selected_ids]
    for row in selected_rows:
        target = destination / row['file']
        target.parent.mkdir(exist_ok=True, parents=True)
        os.link(parent / row['file'], target)
    origin = {name: sha(parent / name) for name in ('config.json', 'cases.json', 'index.json', 'DONE.json')}
    config = json.loads((parent / 'config.json').read_text())
    config['capture_subset'] = {'schema_version': 'mesh-capture-subset/v1', 'parent': str(parent),
                               'parent_metadata_sha256': origin, 'selection': 'longest source prefix per category, tie by case ID; four natural, one per exact category',
                               'selected_ids': sorted(selected_ids), 'purpose': 'memory stress diagnostic; not quality qualification'}
    values = {'config.json': config, 'cases.json': selected, 'index.json': selected_rows,
              'DONE.json': {'derived': True, 'parent': str(parent), 'parent_done_sha256': origin['DONE.json'], 'quality_certified': False}}
    for name, value in values.items():
        (destination / name).write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps({'split': split, 'count': len(selected), 'source_tokens': [r['prefix_tokens'] for r in selected_rows]}))
