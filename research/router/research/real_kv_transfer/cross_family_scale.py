"""Run a frozen-model Llama-to-Qwen scaling experiment in a new directory."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from .cross_family_multigpu import (
    CrossFamilyMultiGpuRuntime, build_cache_from_content, _capture_content_to_device,
)
from .cross_family_prefill import pairs
from .cross_family_scale_data import expand_questions, generate_splits
from .cross_family_scale_eval import evaluate
from .cross_family_training import pack_teacher_forcing


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def event(root: Path, stage: str, **values: Any) -> None:
    record = {'time': time.time(), 'stage': stage, **values}
    print(json.dumps(record, default=str), flush=True)
    with (root / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record, default=str) + '\n')
    write_json(root / 'progress.json', record)


def gpu_observation() -> str:
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.free,utilization.gpu',
                                    '--format=csv,noheader'], text=True)


def cuda_memory() -> list[dict[str, Any]]:
    return [{'device': i, 'allocated_bytes': torch.cuda.memory_allocated(i),
             'reserved_bytes': torch.cuda.memory_reserved(i),
             'peak_allocated_bytes': torch.cuda.max_memory_allocated(i),
             'peak_reserved_bytes': torch.cuda.max_memory_reserved(i),
             'free_bytes': torch.cuda.mem_get_info(i)[0]} for i in (0, 1)]


@torch.no_grad()
def rope_preflight(runtime: Any, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evidence = []
    for case in (cases[0], cases[-1]):
        for name, model, ids in [('source', runtime.source, runtime.source_ids(case['prefix'])),
                                 ('target', runtime.target, runtime.target_ids(case['prefix']))]:
            original = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
            content = _capture_content_to_device(original, model, runtime.mapper_device)
            restored = build_cache_from_content(content, model, normalize_keys=False)
            maximum = 0.0
            for (ka, va), (kb, vb) in zip(pairs(original), pairs(restored), strict=True):
                torch.testing.assert_close(ka.float(), kb.float(), rtol=.02, atol=.04)
                torch.testing.assert_close(va, vb, rtol=0, atol=0)
                maximum = max(maximum, float((ka.float() - kb.float()).abs().max()))
            evidence.append({'model': name, 'case_id': case['id'], 'tokens': ids.shape[1],
                             'key_max_absolute_error': maximum, 'values_bit_equal': True,
                             'tolerance': {'rtol': .02, 'atol': .04}, 'dtype': str(model.dtype)})
    return evidence


def train_update(runtime: CrossFamilyMultiGpuRuntime, case: dict[str, Any], capture: dict[str, Any],
                 optimizer: Any, mse_weight: float = .05, *,
                 counterfactual: tuple[dict[str, Any], dict[str, Any]] | None = None
                 ) -> dict[str, float]:
    """Accumulate every context's questions under exactly one optimizer update."""
    mapper = runtime.mapper
    eos = runtime.target.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    contexts = [(case, capture)]
    if counterfactual is not None:
        contexts.append(counterfactual)
    context_weight = 1.0 / len(contexts)
    optimizer.zero_grad(set_to_none=True)
    ce_mean = 0.0
    mse_mean = 0.0
    question_count = 0
    supervised_count = 0
    for context_case, context_capture in contexts:
        x = context_capture['source'].to(device=runtime.mapper_device, dtype=torch.float32)
        y = context_capture['target'].to(device=runtime.mapper_device, dtype=torch.float32)
        prediction = mapper(x)
        mse = ((prediction - y) / mapper.y_scale).square().mean()
        questions = expand_questions([context_case])
        batches = [
            pack_teacher_forcing(
                runtime.target_tokenizer, [question], runtime.target_input_device, eos
            )
            for question in questions
        ]
        supervised = sum(int((batch['labels'] != -100).sum()) for batch in batches)
        context_ce = 0.0
        for index, batch in enumerate(batches):
            cache = build_cache_from_content(prediction, runtime.target, normalize_keys=False)
            prefix_mask = batch['attention_mask'].new_ones((1, prediction.shape[1]))
            mask = torch.cat((prefix_mask, batch['attention_mask']), dim=-1)
            first = int(torch.nonzero((batch['labels'] != -100).any(dim=0))[0])
            keep = batch['input_ids'].shape[1] - first
            output = runtime.target(input_ids=batch['input_ids'], attention_mask=mask,
                                    past_key_values=cache, use_cache=True, logits_to_keep=keep)
            labels = batch['labels'][:, first:].to(output.logits.device)
            ce = F.cross_entropy(output.logits.float().reshape(-1, output.logits.shape[-1]),
                                 labels.reshape(-1), reduction='sum') / supervised
            objective = ce.to(runtime.mapper_device)
            if index == 0:
                objective = objective + mse_weight * mse
            loss = context_weight * objective
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite answer/cache objective')
            context_ce += float(ce.detach())
            loss.backward(retain_graph=index + 1 < len(batches))
            del output, cache, objective, loss, ce, labels, mask, prefix_mask
        ce_mean += context_weight * context_ce
        mse_mean += context_weight * float(mse.detach())
        question_count += len(questions)
        supervised_count += supervised
        del prediction, x, y, mse, questions, batches
    norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0, error_if_nonfinite=True)
    if not math.isfinite(float(norm)) or float(norm) <= 0:
        raise FloatingPointError('missing or nonfinite mapper gradient')
    optimizer.step()
    if any(p.grad is not None for p in runtime.source.parameters()) or any(p.grad is not None for p in runtime.target.parameters()):
        raise AssertionError('frozen language model accumulated gradients')
    return {'ce': ce_mean, 'mse': mse_mean, 'loss': ce_mean + mse_weight * mse_mean,
            'gradient_norm': float(norm), 'questions': question_count,
            'supervised_tokens': supervised_count}


def metric(summary: dict[str, Any], field: str) -> float:
    """Read evaluator arm statistics without changing selection semantics."""
    arm = summary.get('arms', summary.get('summary', summary)).get('mapped')
    if arm is None:
        raise KeyError(f'evaluator missing mapped arm: {summary.keys()}')
    return float(arm[field])


def checkpoint(path: Path, runtime: Any, step: int, config: dict[str, Any]) -> None:
    temporary = path.with_suffix('.partial')
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in runtime.mapper.state_dict().items()},
                'step': step, 'source': config['source'], 'target': config['target'],
                'rank': config['rank'], 'alignment': 'overlap', 'config': config}, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=202610010)
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--eval-every', type=int, default=128)
    parser.add_argument('--train-count', type=int, default=64)
    parser.add_argument('--dev-count', type=int, default=16)
    parser.add_argument('--test-count', type=int, default=192)
    parser.add_argument('--warmup-count', type=int, default=4)
    parser.add_argument('--buckets', type=int, nargs='+', default=[128, 256, 512, 1024])
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--ridge', type=float, default=.01)
    parser.add_argument('--mse-weight', type=float, default=.05)
    parser.add_argument('--target-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--attention', choices=['sdpa', 'eager'], default='sdpa')
    parser.add_argument('--target-first-gpu-layers', type=int, default=0)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--benchmark-count', type=int, default=16)
    parser.add_argument('--benchmark-repeats', type=int, default=3)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    try:
        torch.set_num_threads(8)
        torch.manual_seed(args.seed)
        config = vars(args).copy()
        config['output'] = str(root)
        config.update(torch=str(torch.__version__), transformers=str(__import__('transformers').__version__),
                      pid=os.getpid(), source_repository='NousResearch/Meta-Llama-3.1-8B-Instruct',
                      target_repository='Qwen/' + Path(args.target).parent.parent.name.replace('models--Qwen--', ''),
                      normalization='no explicit target key renormalization', scope='synthetic eight-record recall')
        source_files = list(Path(__file__).parent.glob('cross_family*.py'))
        config['source_hashes'] = {p.name: sha(p) for p in source_files}
        config['model_config_hashes'] = {name: sha(Path(getattr(args, name)) / 'config.json') for name in ['source', 'target']}
        write_json(root / 'config.json', config)
        source_tokenizer = AutoTokenizer.from_pretrained(args.source, use_fast=True, local_files_only=True)
        target_tokenizer = AutoTokenizer.from_pretrained(args.target, use_fast=True, local_files_only=True)
        event(root, 'prepare_data')
        splits = generate_splits(source_tokenizer, target_tokenizer, seed=args.seed,
                                  train_count=args.train_count, dev_count=args.dev_count,
                                  test_count=args.test_count, warmup_count=args.warmup_count,
                                  buckets=tuple(args.buckets))
        for split, cases in splits.items():
            write_json(root / f'{split}-cases.json', cases)
        write_json(root / 'split-hashes.json', {s: sha(root / f'{s}-cases.json') for s in splits})
        if args.prepare_only:
            write_json(root / 'PREPARED.json', {'time': time.time()})
            return
        if shutil.disk_usage(root).free < 160 * 1024**3:
            raise RuntimeError('need 160 GiB free for captures/checkpoints and reserve')
        write_json(root / 'gpu-before.json', {'observation': gpu_observation(), 'shared_host': True})
        # Admission uses actual free memory, not the advertised total GPU memory.
        target_config = AutoConfig.from_pretrained(args.target, local_files_only=True)
        first_layers = args.target_first_gpu_layers
        device_map: dict[str, Any] = {'': 'cuda:1'}
        if first_layers:
            device_map = {'model.embed_tokens': 0, 'model.rotary_emb': 0,
                          'model.norm': 1, 'lm_head': 1}
            device_map.update({f'model.layers.{i}': (0 if i < first_layers else 1)
                               for i in range(target_config.num_hidden_layers)})
        minimum_gib = (37, 60) if first_layers else (26, 34 if args.target_dtype == 'bfloat16' else 60)
        for device, required in enumerate(minimum_gib):
            free, _ = torch.cuda.mem_get_info(device)
            if free < required * 1024**3:
                raise RuntimeError(f'GPU {device} requires {required} GiB currently free; found {free / 1024**3:.1f}')
        event(root, 'load_models', target_device_map=device_map)
        runtime = CrossFamilyMultiGpuRuntime.from_pretrained(
            args.source, args.target, source_device='cuda:0', mapper_device='cuda:0',
            target_device_map=device_map, target_dtype=getattr(torch, args.target_dtype),
            attention=args.attention, rank=args.rank, normalize_target_keys=False)
        write_json(root / 'models.json', {
            'source': runtime.source.config.to_dict(), 'target': runtime.target.config.to_dict(),
            'mapper_parameters': sum(p.numel() for p in runtime.mapper.parameters()),
            'target_device_map': runtime.target.hf_device_map,
            'source_weights_frozen': all(not p.requires_grad for p in runtime.source.parameters()),
            'target_weights_frozen': all(not p.requires_grad for p in runtime.target.parameters())})
        event(root, 'native_preflight')
        write_json(root / 'memory-after-load.json', cuda_memory())
        write_json(root / 'rope-roundtrip.json', rope_preflight(runtime, splits['warmup']))
        preflight = evaluate(runtime, splits['warmup'], root / 'preflight.jsonl',
                             arms=('native', 'split_native', 'wrong_native', 'no_context'))
        write_json(root / 'preflight-summary.json', preflight)
        if preflight.get('validation_errors'):
            raise RuntimeError(f'invalid preflight: {preflight["validation_errors"][:3]}')
        rows = [json.loads(line) for line in (root / 'preflight.jsonl').read_text().splitlines()]
        native = {r.get('case', r.get('case_id')): r for r in rows if r['arm'] == 'native'}
        split_native = {r.get('case', r.get('case_id')): r for r in rows if r['arm'] == 'split_native'}
        for key, row in native.items():
            other = split_native[key]
            if row['generated_tokens'] != other['generated_tokens'] or row['terminated'] != other['terminated']:
                raise AssertionError('native/split-native preflight mismatch')
        if sum(r['correct'] for r in native.values()) / len(native) < .95:
            raise RuntimeError('receiver native preflight below 95%; do not train on a broken prompt')
        captures = []
        capture_dir = root / 'captures'
        capture_dir.mkdir()
        for i, case in enumerate(splits['train']):
            source = runtime.capture_source(case['prefix'])
            target = runtime.capture_target(case['prefix'])
            item = {'source': source.features.cpu().to(torch.bfloat16),
                    'target': target.cpu().to(torch.bfloat16), 'case_id': case['id'],
                    'source_tokens': source.source_tokens, 'target_tokens': source.target_tokens}
            if item['source'].shape[1] != item['target'].shape[1]:
                raise AssertionError('capture source/target lengths differ')
            path = capture_dir / f'{i:04d}.pt'
            torch.save(item, path)
            captures.append(item)
            del source, target
            event(root, 'capture', completed=i+1, total=len(splits['train']))
        write_json(root / 'capture-manifest.json', [
            {'file': p.name, 'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(capture_dir.glob('*.pt'))])
        event(root, 'ridge', layers=runtime.mapper.weight.shape[0])
        runtime.mapper.fit(captures, args.ridge, runtime.mapper_device)
        write_json(root / 'memory-after-ridge.json', cuda_memory())
        checkpoint(root / 'ridge.pt', runtime, 0, config)
        dev = expand_questions(splits['dev'])
        baseline = evaluate(runtime, dev, root / 'dev-step-00000.jsonl', arms=('mapped',), instrument=False)
        best = (metric(baseline, 'accuracy'), -metric(baseline, 'mean_gold_first_token_nll'))
        checkpoint(root / 'best.pt', runtime, 0, config)
        selection = {'step': 0, 'accuracy': best[0], 'mean_gold_first_token_nll': -best[1],
                     'rule': 'development exact+EOS, lower first-token NLL, earliest tie'}
        write_json(root / 'selection.json', selection)
        optimizer = torch.optim.AdamW(runtime.mapper.parameters(), lr=args.lr, eps=1e-6,
                                      weight_decay=.001, foreach=False)
        rng = random.Random(args.seed + 100)
        order: list[int] = []
        coverage = [0] * len(captures)
        for step in range(1, args.steps + 1):
            if not order:
                order = list(range(len(captures)))
                rng.shuffle(order)
            index = order.pop()
            start = time.perf_counter()
            losses = train_update(runtime, splits['train'][index], captures[index], optimizer, args.mse_weight)
            runtime.sync()
            coverage[index] += 8
            event(root, 'training', step=step, total=args.steps, case_id=splits['train'][index]['id'],
                  seconds=time.perf_counter()-start, cuda_memory=cuda_memory(), **losses)
            if step % args.eval_every == 0 or step == args.steps:
                summary = evaluate(runtime, dev, root / f'dev-step-{step:05d}.jsonl', arms=('mapped',), instrument=False)
                score = (metric(summary, 'accuracy'), -metric(summary, 'mean_gold_first_token_nll'))
                checkpoint(root / 'latest.pt', runtime, step, config)
                if score > best:
                    best = score
                    checkpoint(root / 'best.pt', runtime, step, config)
                    selection.update(step=step, accuracy=best[0], mean_gold_first_token_nll=-best[1])
                    write_json(root / 'selection.json', selection)
                event(root, 'development', step=step, accuracy=score[0], selected_step=selection['step'])
                write_json(root / 'training-coverage.json', [
                    {'case_id': c['id'], 'questions': n} for c, n in zip(splits['train'], coverage, strict=True)])
        del optimizer, captures
        gc.collect()
        torch.cuda.empty_cache()
        selected = torch.load(root / 'best.pt', map_location='cpu', weights_only=True)
        runtime.mapper.load_state_dict(selected['state_dict'])
        del selected
        write_json(root / 'frozen-heldout.json', {'checkpoint_sha256': sha(root / 'best.pt'),
                                                'test_sha256': sha(root / 'test-cases.json'), 'selection': selection})
        event(root, 'heldout', selected_step=selection['step'])
        summary = evaluate(runtime, splits['test'], root / 'heldout.jsonl')
        write_json(root / 'heldout-summary.json', summary)
        if summary.get('validation_errors'):
            raise RuntimeError(f'invalid heldout measurement: {summary["validation_errors"][:3]}')
        from .cross_family_scale_eval import benchmark
        event(root, 'benchmark')
        bench = benchmark(runtime, splits['test'], root / 'benchmark',
                          count_per_bucket=args.benchmark_count, repeats=args.benchmark_repeats)
        write_json(root / 'benchmark-summary.json', bench)
        write_json(root / 'DONE.json', {'time': time.time(), 'selection': selection,
                                      'quality': summary, 'timing': bench,
                                      'quality_certified': False, 'scope': 'synthetic recall scaling experiment'})
        event(root, 'complete', selected_step=selection['step'])
    except BaseException as exc:
        write_json(root / 'FAILED.json', {'time': time.time(), 'error': repr(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
