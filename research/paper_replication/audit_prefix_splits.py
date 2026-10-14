"""Check frozen KV-Lingo inputs for exact cross-split prefix reuse."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def audit(path: Path) -> dict:
    counts = {name: Counter() for name in ('train', 'dev', 'eval')}
    examples = {name: {} for name in counts}
    empty_think = '<think>\n\n</think>\n\n'
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            prefix = row['prefix']
            if prefix.endswith(empty_think):
                prefix = prefix[:-len(empty_think)]
            digest = hashlib.sha256(prefix.encode()).hexdigest()
            split = row['split']
            counts[split][digest] += 1
            examples[split].setdefault(digest, row['id'])
    result = {'normalization': 'remove only terminal empty-think block',
              'rows': {name: sum(count.values()) for name, count in counts.items()},
              'unique_prefixes': {name: len(count) for name, count in counts.items()},
              'pairs': {}, 'pass': True}
    for left, right in (('train', 'dev'), ('train', 'eval'), ('dev', 'eval')):
        overlap = sorted(counts[left].keys() & counts[right].keys())
        result['pairs'][f'{left}__{right}'] = {
            'unique_overlap': len(overlap),
            'examples': [{'sha256': digest, left: examples[left][digest],
                          right: examples[right][digest]} for digest in overlap[:10]]}
        result['pass'] = result['pass'] and not overlap
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    raise SystemExit(0 if result['pass'] else 1)


if __name__ == '__main__':
    main()
