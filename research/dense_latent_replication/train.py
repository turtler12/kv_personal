"""Resumable two-phase independent replication of arXiv:2606.13594v2.

The scientific budget is 30,000 reconstruction and 2,000 generation updates.
Engineering runs explicitly use a separate directory and never seed those runs.
Unspecified optimizer, prompt and batch choices are stored with every checkpoint.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import signal
import statistics
import time
from typing import Any

import torch
import torch.nn.functional as F

from .data import extract_final_answer, score_answer
from .modeling import DenseLatentAdapter, DenseLatentGeometry, apply_rope
from .runtime import (content_to_cache, greedy_generate, load_model, native_controls,
                      prefill_content, receiver_ids, source_ids, suffix_hidden,
                      trace_prompt_ids)


REQUIRED_EVAL_TASKS = {'gsm8k', 'math500', 'arc_challenge', 'mmlu_redux',
                       'medqa', 'openbookqa'}
EVAL_MODES = ('native', 'mapped_aware', 'mapped_unaware', 'no_source')


@dataclass(frozen=True)
class Protocol:
    source: str = 'Qwen/Qwen3-8B'
    target: str = 'Qwen/Qwen3-4B'
    phase1_steps: int = 30000
    phase2_steps: int = 2000
    phase1_lr: float = 1e-3
    phase2_lr: float = 1e-4
    phase1_warmup: int = 1000
    max_source_tokens: int = 1024
    max_trace_tokens: int = 2048
    max_eval_tokens: int = 2048
    effective_batch: int = 1
    seed: int = 20261008
    checkpoint_every: int = 1000
    dev_every: int = 1000
    dev_examples: int = 16
    eval_limit_per_task: int = 0
    engineering: bool = False
    phase1_loss_reduction: str = 'sum'
    phase2_loss_reduction: str = 'sum'
    receiver_checkpointing: bool = True


class IneligibleExample(ValueError):
    """An explicit training-data rejection, distinct from implementation errors."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def append(path: Path, value: dict[str, Any]) -> None:
    with path.open('a') as handle:
        handle.write(json.dumps(value, default=str) + '\n')


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f'empty dataset: {path}')
    ids = [row['id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'duplicate row IDs: {path}')
    return rows


def validate_data(data: Path, *, engineering: bool) -> dict[str, str]:
    """Bind all actual data bytes and enforce the paper evaluation contract."""
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected = {}
    for item in manifest.get('artifacts', []):
        path = Path(item['path'])
        name = str(path.relative_to(data.resolve()) if path.is_absolute() else path)
        expected[name] = item['sha256']
    expected.update({name: item['sha256'] for name, item in manifest.get('files', {}).items()})
    paths = sorted(data.rglob('*.jsonl'))
    hashes = {str(path.relative_to(data)): sha256(path) for path in paths}
    for name, digest in expected.items():
        if hashes.get(name) != digest:
            raise ValueError(f'dataset artifact missing or modified: {name}')
    for name in ['phase1/train.jsonl', 'phase1/dev.jsonl',
                 'phase2/train.jsonl', 'phase2/dev.jsonl']:
        if name not in hashes:
            raise ValueError(f'required dataset missing: {name}')
    eval_paths = sorted((data / 'eval').glob('*.jsonl'))
    if not eval_paths:
        raise ValueError('evaluation data is missing')
    tasks = {row['task'] for path in eval_paths for row in read_rows(path)}
    if not engineering:
        if set(hashes) - set(expected):
            raise ValueError('all paper-run data files require manifest hashes')
        if not REQUIRED_EVAL_TASKS <= tasks:
            raise ValueError(f'missing paper evaluation tasks: {sorted(REQUIRED_EVAL_TASKS - tasks)}')
        if 'engineering' in str(manifest.get('purpose', '')).lower():
            raise ValueError('engineering fixtures cannot seed a paper run')
    return {'manifest.json': sha256(manifest_path), **hashes}


def token_tensor(ids: list[int], device: torch.device) -> torch.Tensor:
    if not ids:
        raise ValueError('empty prompt')
    return torch.tensor([ids], dtype=torch.long, device=device)


def autocast(device: torch.device):
    return (torch.autocast('cuda', dtype=torch.bfloat16)
            if device.type == 'cuda' else nullcontext())


def geometry(source: Any, target: Any) -> DenseLatentGeometry:
    sc, tc = source.config, target.config
    return DenseLatentGeometry(sc.num_hidden_layers, tc.num_hidden_layers,
                              sc.num_key_value_heads, tc.num_key_value_heads,
                              sc.head_dim, tc.head_dim)


def reconstruction_loss(mapped: Any, native: Any, target: Any,
                        reduction: str = 'mean') -> torch.Tensor:
    """Equation 7 raw sum, with a mean option for scale diagnostics."""
    key = mapped[0][0]
    positions = torch.arange(key.shape[-2], device=key.device)[None]
    cos, sin = target.model.rotary_emb(
        torch.zeros(1, key.shape[-2], target.config.hidden_size,
                    device=key.device, dtype=torch.float32), positions)
    total = torch.zeros((), device=key.device)
    count = 0
    for (mk, mv), (nk, nv) in zip(mapped, native, strict=True):
        total = total + (apply_rope(mk.float(), cos, sin) -
                         apply_rope(nk.float(), cos, sin)).square().sum()
        total = total + (mv.float() - nv.float()).square().sum()
        count += mk.numel() + mv.numel()
    if reduction not in {'sum', 'mean'}:
        raise ValueError('unknown reconstruction loss reduction')
    return total if reduction == 'sum' else total / count


def trace_cross_entropy(target: Any, hidden: torch.Tensor, prompt_length: int,
                        trace_ids: list[int], chunk_size: int = 64,
                        reduction: str = 'mean') -> torch.Tensor:
    """Supervise only trace+EOS; chunk the large Qwen vocabulary projection."""
    if len(trace_ids) == 0 or prompt_length < 1:
        raise ValueError('trace and receiver prompt must be non-empty')
    start = prompt_length - 1
    if hidden.shape[1] != prompt_length + len(trace_ids) - 1:
        raise ValueError('teacher forcing position mismatch')
    total = torch.zeros((), device=hidden.device)
    labels = torch.tensor(trace_ids, device=hidden.device, dtype=torch.long)
    for offset in range(0, len(trace_ids), chunk_size):
        end = min(offset + chunk_size, len(trace_ids))
        logits = target.lm_head(hidden[:, start + offset:start + end]).float()
        total = total + F.cross_entropy(logits[0], labels[offset:end], reduction='sum')
    if reduction not in {'sum', 'mean'}:
        raise ValueError('unknown generation loss reduction')
    return total if reduction == 'sum' else total / len(trace_ids)


def phase1_lr(step: int, base: float, warmup: int) -> float:
    return base * min(1.0, step / max(1, warmup))


def _sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class Experiment:
    def __init__(self, args: argparse.Namespace, protocol: Protocol) -> None:
        self.args, self.protocol = args, protocol
        self.root = Path(args.output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        self.stop = False
        self.rng = random.Random(protocol.seed)
        torch.manual_seed(protocol.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(protocol.seed)
        self.models = json.loads(Path(args.models).read_text())
        self.data = Path(args.data)
        self.inputs = validate_data(self.data, engineering=protocol.engineering)
        self.train1 = read_rows(self.data / 'phase1/train.jsonl')
        self.dev1 = read_rows(self.data / 'phase1/dev.jsonl')
        self.train2 = read_rows(self.data / 'phase2/train.jsonl')
        self.dev2 = read_rows(self.data / 'phase2/dev.jsonl')
        self.metadata = {
            'schema': 'dense-latent-independent-replication.v1',
            'paper': 'https://arxiv.org/html/2606.13594v2',
            'protocol': asdict(protocol), 'models': self.models,
            'data_sha256': self.inputs,
            'versions': {name: importlib.metadata.version(name)
                         for name in ['torch', 'transformers', 'numpy', 'sympy']},
            'implementation_choices': ['batch/optimizer/lengths/prompts not in paper',
                'sigmoid gates initialized .5', 'round-to-even depth mapping',
                'SDPA BF16, FP32 master adapter',
                'non-reentrant receiver-layer activation checkpointing during Phase II',
                'final checkpoint, no test selection'],
            'answer_scoring': 'strict final extraction; exact rationals and bounded restricted SymPy grammar; not author-grader parity',
            'source_sha256': {path.name: sha256(path)
                             for path in sorted(Path(__file__).parent.glob('*.py'))},
        }
        metadata_path = self.root / 'manifest.json'
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text())
            if not args.resume or previous != self.metadata:
                raise ValueError('existing run requires --resume and identical inputs/code/protocol')
        else:
            if args.resume:
                raise ValueError('cannot resume a missing run')
            write_json(metadata_path, self.metadata)
        self.event('loading-frozen-models')
        self.source, self.source_tokenizer = load_model(self.models, protocol.source, args.device)
        self.target, self.tokenizer = load_model(self.models, protocol.target, args.device)
        if self.source_tokenizer.get_vocab() != self.tokenizer.get_vocab():
            raise ValueError('this Qwen replication requires identical tokenizer vocabularies')
        self.adapter = DenseLatentAdapter(geometry(self.source, self.target),
                                         layer_chunk_size=4).to(self.device)
        self.trace_dir = self.root / 'receiver-traces'
        self.trace_dir.mkdir(exist_ok=True)
        self.event('models-loaded', adapter_parameters=sum(p.numel() for p in self.adapter.parameters()),
                   geometry=asdict(self.adapter.geometry))
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)

    def request_stop(self, signum: int, _frame: Any) -> None:
        self.stop = True
        self.event('stop-requested', signum=signum)

    def event(self, phase: str, **values: Any) -> None:
        row = {'time': time.time(), 'phase': phase, 'source': self.protocol.source,
               'target': self.protocol.target, **values}
        append(self.root / 'events.jsonl', row)
        write_json(self.root / 'progress.json', row)
        print(json.dumps(row, default=str), flush=True)

    def save(self, stage: str, step: int, optimizer: Any) -> None:
        payload = dict(stage=stage, step=step, metadata=self.metadata,
            adapter=self.adapter.state_dict(), optimizer=optimizer.state_dict(),
            rng=self.rng.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [])
        path = self.root / 'latest.pt'
        torch.save(payload, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        write_json(self.root / 'checkpoint.json', dict(stage=stage, step=step,
                   file=str(path), bytes=path.stat().st_size, time=time.time()))

    def load_resume(self) -> dict[str, Any] | None:
        if not self.args.resume:
            return None
        value = torch.load(self.root / 'latest.pt', map_location=self.device, weights_only=False)
        # Only locally generated, manifest-bound experiment checkpoints are loaded.
        if value['metadata'] != self.metadata:
            raise ValueError('checkpoint metadata mismatch')
        self.adapter.load_state_dict(value['adapter'], strict=True)
        self.rng.setstate(value['rng'])
        torch.set_rng_state(value['torch_rng'].cpu())
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state_all([state.cpu() for state in value['cuda_rng']])
        return value

    def preflight(self) -> None:
        self.event('native-controls')
        controls = native_controls(self.target, self.tokenizer)
        write_json(self.root / 'native-controls.json', controls)
        if controls.get('passed') is not True or controls.get('finite') is not True:
            raise RuntimeError('native cache numerical controls failed; see native-controls.json')
        if not all(not p.requires_grad for model in (self.source, self.target)
                   for p in model.parameters()):
            raise RuntimeError('base models are not frozen')
        self.event('native-controls-complete', controls=controls)

    def phase1_example(self, row: dict[str, Any], *, reduction: str | None = None) -> torch.Tensor:
        ids = self.tokenizer.encode(row['text'], add_special_tokens=False)
        if len(ids) < 2:
            raise ValueError('phase1 context has fewer than two tokens')
        inputs = token_tensor(ids[:self.protocol.max_source_tokens], self.device)
        source = prefill_content(self.source, inputs)
        native = prefill_content(self.target, inputs)
        with autocast(self.device):
            prediction = self.adapter(source)
        return reconstruction_loss(prediction, native, self.target,
                                   reduction or self.protocol.phase1_loss_reduction)

    @torch.no_grad()
    def dev_reconstruction(self) -> float:
        count = min(self.protocol.dev_examples, len(self.dev1))
        return sum(float(self.phase1_example(row, reduction='mean'))
                   for row in self.dev1[:count]) / count

    def receiver_trace(self, row: dict[str, Any]) -> list[int]:
        path = self.trace_dir / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json')
        if path.exists():
            record = json.loads(path.read_text())
            if record['row'] != row or record['receiver_revision'] != self.models[self.protocol.target]['revision']:
                raise ValueError('trace provenance mismatch')
            return record['token_ids']
        prompt = trace_prompt_ids(self.tokenizer, row)
        generated = greedy_generate(self.target, self.tokenizer, None, prompt,
                                    self.protocol.max_trace_tokens)
        if generated['truncated'] or not generated['eos']:
            append(self.root / 'rejected-traces.jsonl', dict(id=row['id'], reason='truncated',
                                                          result=generated))
            raise IneligibleExample('teacher trace truncated')
        text = generated['text']
        if not score_answer(text, row):
            append(self.root / 'rejected-traces.jsonl', dict(id=row['id'], reason='wrong-or-invalid-final-answer',
                                                          result=generated))
            raise IneligibleExample('raw teacher trace final answer does not match training gold')
        # ARC canonical answer relabeling is expressly part of Appendix C.
        if row['task'] in {'arc', 'arc_c', 'arc_challenge', 'ARC-Challenge'}:
            text = text.rstrip() + '\nAnswer: ' + str(row['gold_answer'])
        ids = self.tokenizer.encode(text, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        record = dict(row=row, receiver=self.protocol.target,
                      receiver_revision=self.models[self.protocol.target]['revision'],
                      trace_mode='receiver-self-gold-guided-greedy',
                      prompt_ids=prompt, text=text, token_ids=ids, generated=generated)
        write_json(path, record)
        return ids

    def phase2_example(self, row: dict[str, Any], *, aware: bool) -> torch.Tensor:
        ids = source_ids(self.source_tokenizer, row['question'])
        if len(ids) > self.protocol.max_source_tokens:
            raise IneligibleExample('phase2 source exceeds source-token cap; never truncate question')
        trace = self.receiver_trace(row)
        source = prefill_content(self.source, token_tensor(ids, self.device))
        prompt = receiver_ids(self.tokenizer, row['question'] if aware else None, row['task'])
        teacher_ids = token_tensor(prompt + trace[:-1], self.device)
        with autocast(self.device):
            cache = content_to_cache(self.target, self.adapter(source))
            hidden = suffix_hidden(self.target, teacher_ids, cache,
                                   checkpoint_layers=self.protocol.receiver_checkpointing)
            return trace_cross_entropy(self.target, hidden, len(prompt), trace,
                                       reduction=self.protocol.phase2_loss_reduction)

    def optimize(self, stage: str, resume: dict[str, Any] | None) -> None:
        p = self.protocol
        limit = p.phase1_steps if stage == 'phase1' else p.phase2_steps
        base_lr = p.phase1_lr if stage == 'phase1' else p.phase2_lr
        optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=base_lr,
                                      weight_decay=0, betas=(0.9, 0.999))
        start = 0
        if resume is not None and resume['stage'] == stage:
            optimizer.load_state_dict(resume['optimizer'])
            start = resume['step']
        rows = self.train1 if stage == 'phase1' else self.train2
        if stage == 'phase1' and start == 0:
            self.event('phase1-initial-dev', mse=self.dev_reconstruction())
        self.adapter.train()
        began = time.monotonic()
        for step in range(start + 1, limit + 1):
            if self.stop:
                self.save(stage, step - 1, optimizer)
                raise InterruptedError('checkpoint saved after stop request')
            if stage == 'phase1':
                lr = phase1_lr(step, base_lr, p.phase1_warmup)
                for group in optimizer.param_groups:
                    group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for _ in range(p.effective_batch):
                for attempt in range(64):
                    row = self.rng.choice(rows)
                    try:
                        loss = (self.phase1_example(row) if stage == 'phase1' else
                                self.phase2_example(row, aware=self.rng.random() < .5))
                        break
                    except IneligibleExample as error:
                        append(self.root / 'skipped-phase2.jsonl',
                               dict(step=step, id=row['id'], reason=str(error)))
                else:
                    raise RuntimeError('64 consecutive ineligible phase2 samples')
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'{stage} loss is not finite')
                (loss / p.effective_batch).backward()
                loss_value += float(loss.detach()) / p.effective_batch
                del loss
            norm = float(torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.0,
                                                        error_if_nonfinite=True))
            if norm <= 0:
                raise RuntimeError('adapter gradients are zero')
            optimizer.step()
            metric = dict(stage=stage, step=step, loss=loss_value, grad_norm=norm,
                          lr=optimizer.param_groups[0]['lr'], time=time.time())
            append(self.root / 'metrics.jsonl', metric)
            if step <= 3 or step % 10 == 0 or step == limit:
                _sync(self.device)
                elapsed = time.monotonic() - began
                self.event(stage, **{k: v for k, v in metric.items() if k != 'stage'},
                           seconds_per_step=elapsed / (step - start),
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device)
                               if self.device.type == 'cuda' else 0)
            if stage == 'phase1' and (step % p.dev_every == 0 or step == limit):
                dev = self.dev_reconstruction()
                append(self.root / 'development.jsonl', dict(stage=stage, step=step, mse=dev))
                self.event('phase1-dev', step=step, mse=dev)
            if step % p.checkpoint_every == 0 or step == limit:
                self.save(stage, step, optimizer)
        snapshot = self.root / (stage + '-final.pt')
        if not snapshot.exists():
            temporary = snapshot.with_suffix('.tmp')
            torch.save(dict(adapter=self.adapter.state_dict(), metadata=self.metadata,
                            stage=stage, step=limit), temporary)
            temporary.replace(snapshot)
        del optimizer
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate(self) -> None:
        self.adapter.eval()
        self.event('evaluating')
        output = self.root / 'evaluation-rows.jsonl'
        seen = set()
        no_source_results = {}
        if output.exists():
            with output.open() as handle:
                for line in handle:
                    if line.strip():
                        completed = json.loads(line)
                        seen.add(completed['id'])
                        no_source_results[completed['task']] = completed['arms']['no_source']
        exclusions = []
        for path in sorted((self.data / 'eval').glob('*.jsonl')):
            rows = read_rows(path)
            exclusions.extend(dict(id=row['id'], task=row['task'],
                                   reason='benchmark annotation has no unique valid answer')
                              for row in rows
                              if not row.get('benchmark_labels', {}).get('single_choice_scorable', True))
            rows = [row for row in rows
                    if row.get('benchmark_labels', {}).get('single_choice_scorable', True)]
            if self.protocol.eval_limit_per_task:
                rows = rows[:self.protocol.eval_limit_per_task]
            for index, row in enumerate(rows):
                if row['id'] in seen:
                    continue
                if self.stop:
                    raise InterruptedError('evaluation interrupted; rows are resumable')
                ids = source_ids(self.source_tokenizer, row['question'])
                _sync(self.device)
                begin = time.perf_counter()
                source = prefill_content(self.source, token_tensor(ids, self.device))
                _sync(self.device)
                prefill_ms = (time.perf_counter() - begin) * 1000
                begin = time.perf_counter()
                with autocast(self.device):
                    mapped_content = self.adapter(source)
                _sync(self.device)
                mapping_ms = (time.perf_counter() - begin) * 1000
                arms = {}
                for mode in EVAL_MODES:
                    aware = mode in {'native', 'mapped_aware'}
                    prompt = receiver_ids(self.tokenizer, row['question'] if aware else None,
                                          row['task'])
                    begin = time.perf_counter()
                    cache = content_to_cache(self.target, mapped_content) if mode.startswith('mapped') else None
                    _sync(self.device)
                    build_ms = (time.perf_counter() - begin) * 1000
                    if mode == 'no_source' and row['task'] in no_source_results:
                        # Same target, task-only prompt, greedy decode: identical inputs.
                        result = copy.deepcopy(no_source_results[row['task']])
                        result['reused_identical_prompt'] = True
                    else:
                        result = greedy_generate(self.target, self.tokenizer, cache, prompt,
                                                 self.protocol.max_eval_tokens)
                        if mode == 'no_source':
                            no_source_results[row['task']] = copy.deepcopy(result)
                    extracted = extract_final_answer(result['text'])
                    result.update(correct=bool(score_answer(result['text'], row)),
                                  extracted_answer=extracted, valid_answer=extracted is not None,
                                  receiver_prompt_tokens=len(prompt), cache_build_ms=build_ms)
                    overhead_ms = (prefill_ms + mapping_ms + build_ms
                                   if mode.startswith('mapped') else 0)
                    result['source_inclusive_ttft_ms'] = (overhead_ms +
                        result['timing']['first_token_seconds'] * 1000)
                    result['source_inclusive_total_ms'] = (overhead_ms +
                        result['timing']['total_seconds'] * 1000)
                    arms[mode] = result
                append(output, dict(id=row['id'], task=row['task'], question=row['question'],
                                    gold_answer=row['gold_answer'], source_tokens=len(ids),
                                    source_prefill_ms=prefill_ms, adapter_ms=mapping_ms, arms=arms))
                if index % 10 == 0:
                    self.event('evaluating', benchmark=path.stem, row=index + 1, total=len(rows))
        rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
        summary = {}
        wrong_cache_rows = []
        for task in sorted({row['task'] for row in rows}):
            selected = [row for row in rows if row['task'] == task]
            summary[task] = {mode: {
                'correct': sum(row['arms'][mode]['correct'] for row in selected),
                'total': len(selected),
                'truncated': sum(row['arms'][mode]['truncated'] for row in selected),
                'invalid_answer': sum(not row['arms'][mode]['valid_answer'] for row in selected),
                'median_source_inclusive_ttft_ms': statistics.median(
                    row['arms'][mode]['source_inclusive_ttft_ms'] for row in selected),
                'median_source_inclusive_total_ms': statistics.median(
                    row['arms'][mode]['source_inclusive_total_ms'] for row in selected),
            } for mode in EVAL_MODES}
            if len(selected) > 1:
                for index, row in enumerate(selected):
                    other = selected[(index + 1) % len(selected)]
                    # For task-only unaware prompts this is precisely the result
                    # of injecting the next example's cache, without rerunning
                    # identical deterministic inference or consulting gold labels.
                    result = other['arms']['mapped_unaware']
                    wrong_cache_rows.append(dict(id=row['id'], task=task,
                        wrong_source_id=other['id'], text=result['text'],
                        correct=bool(score_answer(result['text'], row))))
                matched = [row for row in wrong_cache_rows if row['task'] == task]
                summary[task]['wrong_cache_unaware'] = dict(
                    correct=sum(row['correct'] for row in matched), total=len(matched),
                    method='cyclic derangement; reuse identical greedy unaware inference')
            elif not self.protocol.engineering:
                raise ValueError('wrong-cache control requires at least two rows per task')
        write_json(self.root / 'evaluation-exclusions.json', exclusions)
        write_json(self.root / 'wrong-cache-control.json', wrong_cache_rows)
        write_json(self.root / 'evaluation.json', dict(results=summary,
                   engineering=self.protocol.engineering, metadata=self.metadata))
        self.event('complete', results=summary, engineering=self.protocol.engineering)

    def run(self) -> None:
        resume = self.load_resume()
        self.preflight()
        if resume is None or resume['stage'] == 'phase1':
            self.optimize('phase1', resume)
            resume = None
        self.optimize('phase2', resume)
        self.evaluate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source', default='Qwen/Qwen3-8B')
    parser.add_argument('--target', default='Qwen/Qwen3-4B')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--engineering', action='store_true')
    parser.add_argument('--phase1-steps', type=int, default=30000)
    parser.add_argument('--phase2-steps', type=int, default=2000)
    parser.add_argument('--eval-limit-per-task', type=int, default=0)
    args = parser.parse_args()
    if args.phase1_steps < 1 or args.phase2_steps < 1:
        parser.error('both stages require a positive update count')
    if not args.engineering and (args.phase1_steps != 30000 or args.phase2_steps != 2000):
        parser.error('reduced update budgets require --engineering')
    if not args.engineering and args.eval_limit_per_task:
        parser.error('partial evaluation requires --engineering')
    kwargs = dict(source=args.source, target=args.target,
                  phase1_steps=args.phase1_steps, phase2_steps=args.phase2_steps,
                  eval_limit_per_task=args.eval_limit_per_task, engineering=args.engineering)
    if args.engineering:
        kwargs.update(checkpoint_every=2, dev_every=2, dev_examples=2,
                      max_eval_tokens=128, max_source_tokens=256, max_trace_tokens=1024,
                      phase1_warmup=1)
    protocol = Protocol(**kwargs)
    experiment = Experiment(args, protocol)
    try:
        experiment.run()
    except BaseException as error:
        experiment.event('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
