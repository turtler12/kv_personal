"""Freeze a larger development-training dataset; this is not the final test set."""
import hashlib
import json
from pathlib import Path
from router.research.real_kv_transfer.mesh_data import load_wikitext_cases, make_cases

root = Path(__file__).resolve().parent
output = root / 'data-scale-v1'
output.mkdir(exist_ok=False)
pin_path = root / 'data-v2' / 'corpus-pin.json'
pin = json.loads(pin_path.read_text())
paths = [entry['path'] for entry in pin['files']]
sets = {}
for split, per_category, natural_count, seed in [('train', 128, 1024, 20261004), ('dev', 32, 256, 20261005)]:
    exact = make_cases(per_category, seed, record_counts=(8, 16, 32))
    natural = load_wikitext_cases(paths, split=split, count=natural_count, seed=seed,
                                  prefix_chars=1024, continuation_chars=512, pin_path=pin_path)
    sets[split] = exact + natural
    assert len({c['id'] for c in sets[split]}) == len(sets[split])
    assert len({c['article_sha256'] for c in natural}) == natural_count
    for suffix, cases in [('', sets[split]), ('-exact', exact), ('-natural', natural)]:
        (output / f'{split}{suffix}.json').write_text(json.dumps(cases, indent=2) + '\n')
    print(json.dumps({'split': split, 'exact': len(exact), 'unique_natural_articles': len(natural)}), flush=True)
assert not ({c['document'] for c in sets['train']} & {c['document'] for c in sets['dev']})
assert not ({c['article_sha256'] for c in sets['train'] if 'article_sha256' in c} &
            {c['article_sha256'] for c in sets['dev'] if 'article_sha256' in c})
(output / 'corpus-pin.json').write_text(json.dumps(pin, indent=2) + '\n')
(output / 'manifest.json').write_text(json.dumps({
    'quality_certified': False, 'purpose': 'larger training and development only; final test not selected',
    'seeds': {'train': 20261004, 'dev': 20261005}, 'record_counts': [8, 16, 32],
    'natural_prefix_chars': 1024, 'natural_continuation_chars': 512,
    'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob('*.json'))},
}, indent=2) + '\n')
