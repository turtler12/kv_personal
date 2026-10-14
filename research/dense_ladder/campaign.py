"""Run the adjacent Qwen ladder with one model and one adapter resident.

The pilot is separate from the full-budget paper replication. The campaign
fills each rung before advancing, so completed comparisons are available even
when the larger models are still running.
"""
import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from dense_latent_replication.modeling import DenseLatentGeometry
from dense_latent_replication.runtime import load_model
from dense_latent_replication.train import append, read_rows, sha256, write_json
from .cache import CacheLoader, canonical_tokenizer, validate_complete
from .data import PROMPT_PROTOCOL, prepare
from .registry import NODES, SIZES, evaluation_edges, variants
from .train import load_adapter_checkpoint, train_phase1, train_phase2


def release():
    gc.collect()
    torch.cuda.empty_cache()


def event(root, stage, **fields):
    row = dict(stage=stage, time=time.time(), pid=os.getpid(), **fields)
    write_json(root / 'status.json', row)
    append(root / 'events.jsonl', row)
    print(json.dumps(row), flush=True)


def pair_dir(root, source, target):
    return root / 'adapters' / f'{source}-to-{target}'


def train_pair(root, source, target, models_path, steps1, steps2):
    output = pair_dir(root, source, target)
    marker = output / 'complete.json'
    if marker.exists():
        receipt = json.loads(marker.read_text())
        if receipt['phase1_steps'] != steps1 or receipt['phase2_steps'] != steps2:
            raise ValueError('cannot reuse an adapter from a different pilot budget')
        if sha256(output / 'phase2-adapter.pt') != receipt['checkpoint_sha']:
            raise ValueError('completed adapter bytes changed')
        return
    caches = root / 'caches'
    sample = root / 'sample'
    provenance = dict(source_model_revision=NODES[source].revision,
        target_model_revision=NODES[target].revision,
        source_node=source, target_node=target, prompt_protocol=PROMPT_PROTOCOL,
        source_cache_manifest_sha256=sha256(caches / source / 'manifest.json'),
        target_cache_manifest_sha256=sha256(caches / target / 'manifest.json'),
        source_cache_artifacts_sha256=sha256(caches / source / 'artifacts.json'),
        target_cache_artifacts_sha256=sha256(caches / target / 'artifacts.json'),
        sample_manifest_sha=sha256(sample / 'manifest.json'))
    geom = DenseLatentGeometry(NODES[source].layers, NODES[target].layers, 8, 8, 128, 128)
    event(root, 'training-phase1', source=source, target=target, steps=steps1)
    checkpoint = train_phase1(geom, CacheLoader(caches, source, 'phase1'),
        CacheLoader(caches, target, 'phase1'), read_rows(sample / 'phase1.jsonl'),
        output, steps=steps1, checkpoint_every=min(64, steps1),
        provenance=provenance)
    release()
    phase1_export = output / 'phase1-adapter.pt'
    provenance.update(phase1_checkpoint_sha256=sha256(phase1_export), phase1_steps_actual=steps1)
    event(root, 'training-phase2', source=source, target=target, steps=steps2)
    model, _ = load_model(models_path, NODES[target].model_id, 'cuda:0')
    tokenizer = canonical_tokenizer(json.loads(models_path.read_text()))
    adapter, _ = load_adapter_checkpoint(checkpoint, device='cuda:0')
    loader = CacheLoader(caches, source, 'phase2')
    train_phase2(model, tokenizer, adapter, lambda row: loader(row['source_row']),
        read_rows(caches / target / 'traces.jsonl'), output,
        steps=steps2, checkpoint_every=min(16, steps2), provenance=provenance)
    del model, tokenizer, adapter
    release()
    write_json(marker, dict(source=source, target=target, geometry=asdict(geom),
        phase1_steps=steps1, phase2_steps=steps2,
        checkpoint_sha=sha256(output / 'phase2-adapter.pt'), finished=time.time()))


def evaluate_rung(root, left, right, models_path, steps1, steps2):
    from .evaluate import AdapterEvaluation, evaluate_target
    output = root / 'evaluation'
    output.mkdir(exist_ok=True)
    rows = read_rows(root / 'sample/eval.jsonl')
    edges = [edge for edge in evaluation_edges()
             if {edge['train_source'], edge['train_target']} == {left, right}]
    common = dict(study_type='pilot', phase1_steps=steps1, phase2_steps=steps2,
                  sample_manifest_sha=sha256(root / 'sample/manifest.json'),
                  prompt_protocol=PROMPT_PROTOCOL, include_mapped_aware=False,
                  adapter_train_source=None, adapter_train_target=None, checkpoint_sha=None)
    for target in dict.fromkeys(edge['target'] for edge in edges):
        selected = [edge for edge in edges if edge['target'] == target]
        if all((output / f"{edge['source']}-to-{target}.jsonl").exists() for edge in selected):
            continue
        event(root, 'evaluating-target', target=target, rung=[left, right])
        model, _ = load_model(models_path, NODES[target].model_id, 'cuda:0')
        tokenizer = canonical_tokenizer(json.loads(models_path.read_text()))
        baseline_done = (output / f'{target}-baselines.jsonl').exists()
        for edge in selected:
            path = output / f"{edge['source']}-to-{target}.jsonl"
            if path.exists():
                continue
            trained = pair_dir(root, edge['train_source'], edge['train_target'])
            receipt = json.loads((trained / 'complete.json').read_text())
            adapter, _ = load_adapter_checkpoint(trained / 'phase2-adapter.pt', device='cuda:0')
            loader = CacheLoader(root / 'caches', edge['source'], 'eval')
            spec = AdapterEvaluation(f"{edge['source']}-to-{target}", adapter,
                {**common, 'source_node': edge['source'], 'regime': edge['regime'],
                 'adapter_train_source': edge['train_source'],
                 'adapter_train_target': edge['train_target'],
                 'checkpoint_sha': receipt['checkpoint_sha'],
                 'source_model_revision': NODES[edge['source']].revision,
                 'source_cache_artifacts_sha256': sha256(root / 'caches' / edge['source'] / 'artifacts.json'),
                 'target_model_revision': NODES[target].revision},
                cache_loader=lambda row: loader(row)['content'])
            # Baselines are written into a separate file once per receiver;
            # every later adapter uses the identical paired question sample.
            temporary = output / f"{edge['source']}-to-{target}.pending.jsonl"
            evaluate_target(model, tokenizer, rows, spec.cache_loader, [spec], target,
                temporary, common, 'cuda:0', emit_baselines=not baseline_done)
            observations = read_rows_with_duplicate_ids(temporary)
            baseline = [row for row in observations if row['mode'] in {'native', 'no_source'}]
            mapped = [row for row in observations if row['mode'] not in {'native', 'no_source'}]
            if baseline:
                atomic_rows(output / f'{target}-baselines.jsonl', baseline)
                baseline_done = True
            atomic_rows(path, mapped)
            temporary.unlink()
            del adapter, spec
            release()
            event(root, 'edge-evaluated', source=edge['source'], target=target,
                  regime=edge['regime'], examples=len(rows))
        del model, tokenizer
        release()


def read_rows_with_duplicate_ids(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--phase1-steps', type=int, default=256)
    p.add_argument('--phase2-steps', type=int, default=32)
    p.add_argument('--eval-per-task', type=int, default=32)
    args = p.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    models = json.loads(args.models.read_text())
    config = dict(schema='dense-ladder-campaign.v1', study_type='pilot',
        nodes={key: value.record() for key, value in NODES.items()},
        phase1_steps=args.phase1_steps, phase2_steps=args.phase2_steps,
        eval_per_task=args.eval_per_task, models_sha256=sha256(args.models),
        code_sha256={str(path.relative_to(Path(__file__).parent)): sha256(path)
                     for path in sorted(Path(__file__).parent.glob('*.py'))})
    manifest = root / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('campaign code/config/model manifest changed; use a new run directory')
    write_json(manifest, config)
    tokenizer = canonical_tokenizer(models)
    prepare(args.data, root / 'sample', tokenizer, eval_per_task=args.eval_per_task)
    del tokenizer
    write_json(root / 'planned-edges.json', [dict(source_node=edge['source'],
        target_node=edge['target'], regime=edge['regime']) for edge in evaluation_edges()])
    try:
        for left, right in zip(SIZES, SIZES[1:]):
            for node in dict.fromkeys(variants(left) + variants(right)):
                if (root / 'caches' / node / 'complete.json').exists():
                    validate_complete(root / 'caches', node, sha256(root / 'sample/manifest.json'))
                    continue
                event(root, 'capturing-model', node=node, rung=[left, right])
                subprocess.run([sys.executable, '-u', '-m', 'dense_ladder.cache',
                    '--root', str(root / 'caches'), '--sample', str(root / 'sample'),
                    '--models', str(args.models), '--node', node], check=True)
            for source, target in [(left, right), (right, left)]:
                train_pair(root, source, target, args.models, args.phase1_steps, args.phase2_steps)
            evaluate_rung(root, left, right, args.models, args.phase1_steps, args.phase2_steps)
            event(root, 'rung-complete', rung=[left, right])
        event(root, 'complete', trained_adapters=10, evaluated_edges=len(evaluation_edges()))
    except BaseException as error:
        event(root, 'failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
