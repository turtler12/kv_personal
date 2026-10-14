"""Development-only native Qwen 32K/64K feasibility; never a transfer pass.

Each invocation creates a fresh output directory. All requested inputs are frozen
before loading weights. Use --budgets 65536 for one process per budget.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from chat_protocol import ChatProtocol
from data import generate_case
from modeling import FrozenLM
from tokenization import encode_with_offsets

SOURCE_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SOURCE_PATH = '/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-8B/snapshots/' + SOURCE_REVISION
TASKS = ('lookup', 'composition', 'prose')
NOTICE = 'development-only source-native feasibility; NOT a transfer pass'
INSTRUCTION = '\nGive only the exact answer, with no explanation.'
MAX_NEW_TOKENS = 64


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def append_json(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def config_for_budget(base, budget):
    """Reconstruct config before loading so TF5 resolves legacy rope_scaling."""
    if budget not in (32768, 65536):
        raise ValueError('only native 32768 and explicit YaRN 65536 are supported')
    values = base.to_dict()
    previous_rope = values.pop('rope_parameters', None) or {}
    values.pop('rope_scaling', None)
    theta = previous_rope.get('rope_theta', values.get('rope_theta', 1000000.0))
    values.update(max_position_embeddings=budget, rope_theta=theta)
    values['rope_scaling'] = (None if budget == 32768 else {
        'rope_type': 'yarn', 'factor': 2.0, 'original_max_position_embeddings': 32768})
    config = type(base)(**values)
    resolved = config.to_dict()
    rope = resolved.get('rope_parameters') or resolved.get('rope_scaling') or {}
    if rope.get('rope_theta', resolved.get('rope_theta')) != theta:
        raise ValueError('resolved model config does not preserve the base rope_theta')
    if budget == 65536 and not (
        rope.get('rope_type', rope.get('type')) == 'yarn'
        and rope.get('factor') == 2.0
        and rope.get('original_max_position_embeddings') == 32768
    ):
        raise ValueError('resolved model config does not retain the explicit YaRN contract')
    if budget == 32768 and rope.get('rope_type', rope.get('type', 'default')) != 'default':
        raise ValueError('native control unexpectedly has scaled RoPE')
    return config


def length_gate(prompt_tokens, budget, max_new_tokens=MAX_NEW_TOKENS):
    if prompt_tokens + max_new_tokens > budget:
        return 'full_prompt_plus_decode_exceeds_budget'
    if prompt_tokens < 0.95 * budget:
        return 'observed_prompt_below_95_percent_of_budget'
    return None


def freeze_case(tokenizer, protocol, *, index, budget, task, seed):
    # Reserve covers generation, chat wrapper, instruction, and boundary merges.
    reserve = MAX_NEW_TOKENS + len(protocol.front) + len(protocol.back)
    reserve += len(tokenizer.encode('\n\n' + INSTRUCTION, add_special_tokens=False)) + 16
    case = generate_case('dev', index, budget, tokenizer, task=task, seed=seed, reserve=reserve)
    question = '\n\n' + case['suffix'] + INSTRUCTION
    content = case['prefix'] + question
    content_ids, offsets = encode_with_offsets(tokenizer, content)
    prompt_ids = protocol.prefix(content_ids) + list(protocol.back)
    template_ids = list(tokenizer.apply_chat_template(
        [{'role': 'user', 'content': content}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False))
    if prompt_ids != template_ids:
        raise ValueError('full input framing differs from actual source chat template')
    prefix_ids, prefix_offsets = encode_with_offsets(tokenizer, case['prefix'])
    positions = []
    for position in case['fact_positions']:
        lo, hi = position['char_start'], position['char_end']
        span = [i for i, (a, b) in enumerate(prefix_offsets) if b > lo and a < hi]
        full_span = [i for i, (a, b) in enumerate(offsets) if b > lo and a < hi]
        if not span or not full_span:
            raise ValueError('fact has no source-token span')
        positions.append({**position, 'source_prefix_token_start': span[0],
                          'source_prefix_token_end': span[-1] + 1,
                          'full_prompt_token_start': len(protocol.front) + full_span[0],
                          'full_prompt_token_end': len(protocol.front) + full_span[-1] + 1})
    result = dict(id=case['id'], split='dev', task=task, index=index, budget=budget,
                  seed=seed, placement_stratum=case['metadata']['placement_stratum'],
                  placement_strata=case['metadata']['placement_strata'],
                  prefix=case['prefix'], question=question, expected_answer=case['answer'],
                  source_prefix_tokens=len(prefix_ids), prompt_tokens=len(prompt_ids),
                  max_new_tokens=MAX_NEW_TOKENS, prompt_ids=prompt_ids,
                  fact_positions=positions, generation_metadata=case['metadata'],
                  validation_error=length_gate(len(prompt_ids), budget))
    result['input_sha256'] = digest(result)
    return result


def freeze_inputs(tokenizer, protocol, args, output):
    records = {}
    for budget in args.budgets:
        rows = []
        directory = output / str(budget)
        directory.mkdir()
        for slot in range(args.count):
            index = args.index_start + slot
            # Consecutive twelve slots cover all three tasks and four strata.
            task = TASKS[slot % len(TASKS)]
            try:
                row = freeze_case(tokenizer, protocol, index=index, budget=budget,
                                  task=task, seed=args.seed)
            except Exception:
                row = dict(index=index, task=task, budget=budget, split='dev',
                           placement_stratum=index % 4, validation_error='input_preparation_error',
                           error=traceback.format_exc())
                row['input_sha256'] = digest(row)
            append_json(directory / 'inputs.jsonl', row)
            rows.append(row)
        records[budget] = rows
    atomic_json(output / 'inputs-manifest.json', dict(
        notice=NOTICE, frozen_before_model_load=True,
        files={str(b): hashlib.sha256((output / str(b) / 'inputs.jsonl').read_bytes()).hexdigest()
               for b in records}, row_hashes={str(b): [r['input_sha256'] for r in rows]
                                            for b, rows in records.items()}))
    return records


def normalized_answer(value):
    return ' '.join(value.strip().strip('\"\'`').rstrip('.').split())


def freeze_verification(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable or model.training:
        raise RuntimeError('source model is not frozen in evaluation mode')
    return dict(trainable_parameters=trainable, total_parameters=sum(p.numel() for p in model.parameters()),
                training=model.training)


def memory():
    return dict(allocated_bytes=torch.cuda.memory_allocated(0),
                reserved_bytes=torch.cuda.memory_reserved(0),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(0))


def score_row(frozen, tokenizer, row, eos_ids):
    """No raw cache capture or reconstruction: direct native full-prompt decode."""
    error = length_gate(len(row['prompt_ids']), row['budget'])
    if error:
        raise ValueError(error)
    frozen.forward_lengths.clear()
    ids, ended, first = frozen.decode(None, row['prompt_ids'], eos_ids=eos_ids,
                                     max_new_tokens=MAX_NEW_TOKENS)
    answer = tokenizer.decode(ids, skip_special_tokens=True)
    result = dict(answer_ids=ids, decoded_answer=answer, expected_answer=row['expected_answer'],
                  exact=normalized_answer(answer) == normalized_answer(row['expected_answer']),
                  ended=ended, termination='eos' if ended else 'max_new_tokens',
                  eos_ids=eos_ids, forward_lengths=list(frozen.forward_lengths),
                  first_logits_finite=bool(torch.isfinite(first).all()),
                  actual_prompt_plus_generated=len(row['prompt_ids']) + len(ids))
    del first
    return result


def summarize(rows, requested):
    scored = [row for row in rows if row['status'] == 'scored']
    correct = sum(row['exact'] for row in scored)
    return dict(notice=NOTICE, transfer_pass=False, requested=requested, recorded=len(rows),
                scored=len(scored), correct=correct,
                accuracy_scored=correct / len(scored) if scored else None,
                correct_fraction_of_all_requested=correct / requested,
                errors=sum(row['status'] == 'error' for row in rows),
                invalid=sum(row['status'] == 'invalid' for row in rows),
                terminated=sum(row['ended'] for row in scored))


def run_budget(args, output, budget, inputs, tokenizer, base_config):
    directory = output / str(budget)
    rows = []
    frozen = model = None
    config = config_for_budget(base_config, budget)
    manifest = dict(notice=NOTICE, source='Qwen/Qwen3-8B', source_revision=SOURCE_REVISION,
                    source_path=SOURCE_PATH, resolved_config=config.to_dict(),
                    config_sha256=digest(config.to_dict()), budget=budget,
                    dtype='bfloat16', attention='sdpa', placement={'source': 'cuda:0'},
                    visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    torch=torch.__version__, transformers=transformers.__version__)
    atomic_json(directory / 'manifest.json', manifest)
    load_error = None
    load_start = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('real-model feasibility requires an admitted CUDA GPU')
        model = AutoModelForCausalLM.from_pretrained(
            SOURCE_PATH, config=config, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 'cuda:0'}, attn_implementation='sdpa')
        frozen = FrozenLM(model)
        manifest['freeze_verification'] = freeze_verification(model)
        manifest['resolved_config'] = model.config.to_dict()
        manifest['config_sha256'] = digest(manifest['resolved_config'])
        manifest['runtime_dtype'] = str(frozen.dtype)
        manifest['runtime_devices'] = sorted({str(p.device) for p in model.parameters()})
        manifest['gpu'] = dict(name=torch.cuda.get_device_name(0),
                               total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        if frozen.dtype != torch.bfloat16 or manifest['runtime_devices'] != ['cuda:0']:
            raise RuntimeError('loaded source violates BF16 single-device placement')
        eos = model.generation_config.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else list(eos)
    except Exception:
        load_error = traceback.format_exc()
        manifest['load_error'] = load_error
    manifest['load_seconds'] = time.perf_counter() - load_start
    atomic_json(directory / 'manifest.json', manifest)
    for position, source in enumerate(inputs):
        row = {key: source[key] for key in ('index', 'task', 'budget', 'split',
                                            'placement_stratum', 'input_sha256')}
        row.update(notice=NOTICE, config_sha256=manifest['config_sha256'], exact=None)
        start = time.perf_counter()
        if source['validation_error']:
            row.update(status='invalid', error=source.get('error', source['validation_error']))
        elif load_error:
            row.update(status='error', error=load_error, stage='model_load')
        else:
            try:
                torch.cuda.synchronize(0)
                torch.cuda.reset_peak_memory_stats(0)
                row.update(memory_before=memory())
                row.update(score_row(frozen, tokenizer, source, eos_ids))
                torch.cuda.synchronize(0)
                row.update(status='scored')
            except Exception:
                row.update(status='error', error=traceback.format_exc(),
                           forward_lengths=list(frozen.forward_lengths))
            finally:
                row['memory_after'] = memory()
                gc.collect()
                torch.cuda.empty_cache()
        row['elapsed_seconds'] = time.perf_counter() - start
        append_json(directory / 'rows.jsonl', row)
        rows.append(row)
        atomic_json(directory / 'status.json', dict(stage='running', completed=position + 1,
                                                  requested=len(inputs), time=time.time()))
    summary = summarize(rows, len(inputs))
    atomic_json(directory / 'summary.json', summary)
    atomic_json(directory / 'status.json', dict(stage='complete', time=time.time(), **summary))
    del frozen, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budgets', nargs='+', type=int, choices=(32768, 65536), default=[32768, 65536])
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261013)
    parser.add_argument('--index-start', type=int, default=10000)
    args = parser.parse_args()
    if args.count != 12 or args.index_start < 0 or len(set(args.budgets)) != len(args.budgets):
        parser.error('use exactly 12 cases, nonnegative index-start, and distinct budgets')
    output = args.output if args.output.is_absolute() else args.root / args.output
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'status.json', dict(stage='preparing_inputs', notice=NOTICE, pid=os.getpid()))
    try:
        torch.manual_seed(args.seed)
        torch.set_num_threads(8)
        tokenizer = AutoTokenizer.from_pretrained(SOURCE_PATH, local_files_only=True)
        protocol = ChatProtocol.build(tokenizer)
        if not protocol.thinking_disabled:
            raise ValueError('Qwen non-thinking framing is required')
        inputs = freeze_inputs(tokenizer, protocol, args, output)
        base = AutoConfig.from_pretrained(SOURCE_PATH, local_files_only=True)
        atomic_json(output / 'manifest.json', dict(
            notice=NOTICE, args={key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
            protocol=dict(front=protocol.front, back=protocol.back, thinking_disabled=True),
            source_files={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ('source64_feasibility.py', 'data.py', 'modeling.py',
                                       'chat_protocol.py', 'tokenization.py')}))
        summaries = {}
        for budget in args.budgets:
            atomic_json(output / 'status.json', dict(stage='evaluating', budget=budget, time=time.time()))
            summaries[str(budget)] = run_budget(args, output, budget, inputs[budget], tokenizer, base)
        computationally_complete = all(
            summary['recorded'] == summary['scored'] == args.count
            and summary['errors'] == 0 and summary['invalid'] == 0
            for summary in summaries.values())
        atomic_json(output / 'summary.json', dict(
            notice=NOTICE, transfer_pass=False, budgets=summaries,
            computationally_complete=computationally_complete))
        atomic_json(output / 'status.json', dict(
            stage='complete' if computationally_complete else 'failed',
            notice=NOTICE, time=time.time(), computationally_complete=computationally_complete))
        return 0 if computationally_complete else 1
    except BaseException:
        atomic_json(output / 'status.json', dict(stage='failed', notice=NOTICE,
                                               error=traceback.format_exc(), time=time.time()))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
