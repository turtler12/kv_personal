"""Build ZebraLogic8 + BigCodeBench8 from verified existing project data pins.

No downloads, generation, or code execution: reads three staged files and uses
canonical kvt rendering. BigCodeBench gold is intentionally an empty text field;
correctness is determined by its pinned, isolated executable test harness by ID.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from kvt.config.load import load_evals, load_globals, to_dict
from kvt.evals.benches.core import salted_sha
from kvt.evals.benches.generation import BcbBench
from kvt.evals.benches.reasoning import ZebraBench

FILES = {
    'zebralogic.parquet': ('reason/WildEval__ZebraLogic/0a473f5a0054/mc_mode/test-00000-of-00001.parquet',
                         '017e6a490cb341c28247ed1beb6e5171fd5727b353275e814a19514ed3c8725f'),
    'bcb-eval-v1.json': ('bcb/bcb-eval-v1.json',
                        '50c3ba892c5d5d42debb883b8309ff14a5cb635926e2a0252ec72b95191738b7'),
    'bcb_scorable.json': ('bcb/bcb_scorable.json',
                        '6154e14c46f2e30fbf1ec23f0eb73bc4c65139912bad677c26dd62f02708088b'),
}


def build(source_dir):
    evals, rules = load_evals().evals, load_globals()
    for name, (_, sha) in FILES.items():
        if hashlib.sha256((source_dir / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f'{name}: different from inspected original project pin')
    previous = os.environ.get('KVT_HOT')
    try:
        with tempfile.TemporaryDirectory(prefix='inkling-extra-pins-') as temp:
            for name, (rel, _) in FILES.items():
                dest = Path(temp) / 'data/eval-raw' / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to((source_dir / name).resolve())
            os.environ['KVT_HOT'] = temp
            zebra = ZebraBench(name='zebralogic_cot', version='v2')
            z = zebra.items('eval', prompt=evals['zebralogic@off'].prompt, rules=rules)
            selected_z = []
            for bucket in ('small', 'medium', 'large', 'xlarge'):
                group = sorted((r for r in z if r.meta['bucket'] == bucket),
                               key=lambda r: salted_sha('inkling-pilot-42', r.id))
                selected_z.extend(group[:2])
            if len(selected_z) != 8:
                raise ValueError('ZebraLogic needs two examples per difficulty bucket')
            bcb = BcbBench(name='bcb', task='bcb')
            b = bcb.items('eval', prompt=evals['bcb@off'].prompt, rules=rules)
            scorable = set(json.loads((source_dir / 'bcb_scorable.json').read_text())['scorable'])
            selected_b, groups = [], set()
            for item in sorted(b, key=lambda r: salted_sha('inkling-pilot-42', r.id)):
                if item.id in scorable and item.doc not in groups:
                    selected_b.append(item)
                    groups.add(item.doc)
                    if len(selected_b) == 8:
                        break
            if len(selected_b) != 8:
                raise ValueError('BigCodeBench needs eight scorable distinct groups')
    finally:
        if previous is None:
            os.environ.pop('KVT_HOT', None)
        else:
            os.environ['KVT_HOT'] = previous
    pools = {'zebralogic@off': [asdict(r) for r in selected_z], 'bcb@off': [asdict(r) for r in selected_b]}
    provenance = {'evals': {}, 'globals': to_dict(rules)}
    data = json.loads((source_dir / 'bcb-eval-v1.json').read_text())
    details = {
        'zebralogic@off': dict(bench_version='v2', files=['zebralogic.parquet'],
            selection='two per difficulty bucket; SHA256(inkling-pilot-42 NUL item-id)',
            dataset='WildEval/ZebraLogic', revision='0a473f5a0054835754ed156d5a79c6ce27178bb1', split='mc_mode/test',
            remote_root='/home/ubuntu/kvt-hot/data/eval-raw/',
            note='Visible-CoT thinking-off generation protocol from existing zebralogic@off.'),
        'bcb@off': dict(bench_version='v1', files=['bcb-eval-v1.json', 'bcb_scorable.json'],
            selection='first scorable item per group in SHA256(inkling-pilot-42 NUL item-id) order; eight groups',
            dataset='bigcode/bigcodebench', revision='b74c0d0bf70d2c0bc459be537895cca163007f1a',
            split='v0.1.4 scorable canonical eval500', remote_root='/home/ubuntu/kvt-q38-hot/data/eval-raw/',
            note='Explicit BigCodeBench task from Qwen website tab; not a DevEval substitute score. '
                 'Scoring requires pinned BigCodeBench sandbox; test/gold code is not in inference input.',
            dataset_pin=data['data']),
    }
    for name, detail in details.items():
        files = detail.pop('files')
        remote_root = detail.pop('remote_root')
        provenance['evals'][name] = dict(spec=to_dict(evals[name]), **detail, sources=[
            dict(path=str((source_dir / f).resolve()), sha256=FILES[f][1],
                 origin=f'ssh://ubuntu@192.222.53.65{remote_root}{FILES[f][0]}') for f in files])
    return dict(pools=pools, provenance=provenance, exclusions={
        'deveval': 'No eval-deveval-v2 or canonical raw/scorer data on inspected hot roots; '
                   'taskdata/deveval-v1.json is training/validation data and is excluded.',
        'locomo': 'No eval-locomo-v1 pin on either inspected hot root.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_dir)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'items': {name: len(rows) for name, rows in result['pools'].items()},
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
