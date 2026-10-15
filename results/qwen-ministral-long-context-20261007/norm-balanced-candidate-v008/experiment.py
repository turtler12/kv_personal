"""Reproducible Qwen → Ministral cache training and long-context evaluation.

Each invocation owns a new attempt directory. Native receiver context passes
are explicitly confined to calibration, teacher targets and reference arms.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, MistralCommonBackend

from chat_protocol import ChatProtocol
from data import generate_case
from modeling import CacheMapper, FrozenLM, raw_join, raw_slice, raw_to, supervised_objective
from tokenization import encode_with_offsets, boundary_alignment
from natural_data import parse_natural_answer, select_natural_wrong_source_case
from norm_balance import balanced_weight, frozen_audit

SOURCE_PATH = '/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
SOURCE_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
TARGET_REVISION = '62fe147ff09274aafff903249ac86f3e6c827a85'
TASKS = ('lookup', 'composition', 'prose')
DEFAULT_TRAINING_BUDGETS = (2048, 4096, 2048, 8192, 2048, 16384, 4096, 32768)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalized_answer(value):
    return ' '.join(value.strip().strip('"\'`').rstrip('.').split())


def synchronize():
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def timed(function):
    synchronize()
    start = time.perf_counter()
    result = function()
    synchronize()
    return result, 1000 * (time.perf_counter() - start)


def cache_supervision_positions(policy, front_length, target_prefix, *,
                                case=None, tokenizer=None, device='cuda:1'):
    """Choose 128 training-only cache positions, retaining their exact provenance.

    Fact spans use overlap with the full-prefix tokenizer offsets, including a
    token that crosses a fact edge. Separately encoding a fact substring would
    give incorrect positions when its boundary is inside a merged token.
    """
    if policy not in ('uniform', 'fact-mixed'):
        raise ValueError('unsupported cache supervision policy')
    if type(front_length) is not int or not 0 <= front_length < len(target_prefix):
        raise ValueError('cache supervision requires nonempty content after the prologue')
    count = 128 if policy == 'uniform' else 64
    uniform = torch.linspace(front_length, len(target_prefix) - 1,
                             steps=count, device=device).long()
    facts = []
    fact_indexes = []
    if policy == 'fact-mixed':
        if not isinstance(case, dict) or case.get('split') != 'train' or case.get('task') not in TASKS:
            raise ValueError('fact-mixed cache supervision requires a synthetic training case')
        text = case.get('prefix')
        spans = case.get('fact_positions')
        if not isinstance(text, str) or not isinstance(spans, list) or not 1 <= len(spans) <= 64:
            raise ValueError('fact-mixed requires between one and 64 fact spans')
        bounds = []
        for span in spans:
            if not isinstance(span, dict):
                raise ValueError('invalid fact span')
            start, end = span.get('char_start'), span.get('char_end')
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError('invalid fact character bounds')
            bounds.append((start, end))
        ordered = sorted(bounds)
        if any(end > next_start for (_, end), (next_start, _) in zip(ordered, ordered[1:])):
            raise ValueError('fact character spans must not overlap')
        ids, offsets = encode_with_offsets(tokenizer, text)
        if list(target_prefix[front_length:]) != ids:
            raise ValueError('fact offsets do not match the actual target content tokens')
        for fact_number, (start, end) in enumerate(bounds):
            eligible = [front_length + index for index, (left, right) in enumerate(offsets)
                        if (left < end and right > start)
                        or (left == right and start <= left < end)]
            if not eligible:
                raise ValueError('fact span has no overlapping target tokens')
            quota = 64 // len(bounds) + int(fact_number < 64 % len(bounds))
            # Integer arithmetic makes fact selection device-independent; repeats
            # intentionally retain equal per-fact weight for short facts.
            if quota >= len(eligible):
                positions = [eligible[index * len(eligible) // quota] for index in range(quota)]
            else:
                positions = [eligible[index * (len(eligible) - 1) // (quota - 1)]
                             if quota > 1 else eligible[0] for index in range(quota)]
            fact_indexes.extend(positions)
            facts.append(dict(fact_number=fact_number, char_start=start, char_end=end,
                              eligible_positions=eligible, eligible_token_count=len(eligible),
                              sample_count=quota, positions=positions,
                              duplicate_count=quota - len(set(positions))))
    indexes = (torch.cat((uniform, torch.tensor(fact_indexes, dtype=torch.long, device=device)))
               if fact_indexes else uniform)
    positions = indexes.tolist()
    return indexes, dict(policy=policy, positions=positions, sample_count=len(positions),
                         uniform_sample_count=count, fact_sample_count=len(fact_indexes),
                         supervised_fact_count=len(facts), facts=facts,
                         duplicate_count=len(positions) - len(set(positions)),
                         fact_duplicate_count=len(fact_indexes) - len(set(fact_indexes)))


class Experiment:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.output)
        self.out.mkdir(parents=True, exist_ok=False)
        self.started = time.time()
        self._natural = {}
        self.status('loading')
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('high')
        if torch.cuda.device_count() != 2:
            raise RuntimeError('each candidate requires exactly two isolated visible GPUs')
        target_info = json.loads((Path(args.root) / 'target-path.json').read_text())
        if target_info['revision'] != TARGET_REVISION:
            raise RuntimeError('unexpected receiver revision')
        self.source_tokenizer = AutoTokenizer.from_pretrained(SOURCE_PATH, local_files_only=True)
        self.target_tokenizer = MistralCommonBackend.from_pretrained(target_info['path'], local_files_only=True)
        self.source_protocol = ChatProtocol.build(self.source_tokenizer)
        self.target_protocol = ChatProtocol.build(self.target_tokenizer)
        source_model = AutoModelForCausalLM.from_pretrained(
            SOURCE_PATH, local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 'cuda:0'}, attn_implementation='sdpa')
        target_model = AutoModelForImageTextToText.from_pretrained(
            target_info['path'], local_files_only=True, dtype=torch.bfloat16,
            device_map={'': 'cuda:1'}, attn_implementation='sdpa')
        self.source = FrozenLM(source_model)
        self.target = FrozenLM(target_model)
        self.prologue_raw = self.target.capture(self.target_protocol.front)
        self.source_prologue_raw = self.source.capture(self.source_protocol.front)
        eos = target_model.generation_config.eos_token_id
        self.eos = [int(eos)] if isinstance(eos, int) else [int(x) for x in eos]
        self.answer_eos = self.eos[0]
        source_eos = source_model.generation_config.eos_token_id
        self.source_eos = [int(source_eos)] if isinstance(source_eos, int) else [int(x) for x in source_eos]
        self.mapper = CacheMapper(len(self.source.layers), len(self.target.layers),
                                  self.source.width, self.target.width, rank=args.rank).to('cuda:0')
        self.mapper.training_policy(args.mode)
        self.manifest = dict(args=vars(args), source_revision=SOURCE_REVISION,
                             target_revision=TARGET_REVISION,
                             source_config=source_model.config.to_dict(),
                             target_config=target_model.config.to_dict(),
                             source_front=self.source_protocol.front,
                             source_back=self.source_protocol.back,
                             target_front=self.target_protocol.front,
                             target_back=self.target_protocol.back,
                             mapper_geometry=self.mapper.geometry,
                             source_representation='pre-key-normalization, pre-RoPE augmented K/V',
                             receiver_context_prefill_in_translated_arm=False,
                             visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                             placement=dict(source='cuda:0', translator='cuda:0', receiver='cuda:1'),
                             devices=[dict(logical_index=i, name=torch.cuda.get_device_name(i),
                                           total_memory_bytes=torch.cuda.get_device_properties(i).total_memory)
                                      for i in range(2)],
                             peer_access_capable=torch.cuda.can_device_access_peer(0, 1),
                             transport='local CUDA Tensor.to transfer; included in translation timing',
                             dtype=dict(language_models='bfloat16', mapper='float32', transferred_kv='bfloat16'),
                             torch=torch.__version__)
        if args.natural_bundle:
            self.manifest['natural_data_manifest'] = json.loads(
                (Path(args.natural_bundle) / 'manifest.json').read_text())
        atomic_json(self.out / 'manifest.json', self.manifest)
        self.status('ready')

    def status(self, stage, **fields):
        atomic_json(self.out / 'status.json', dict(stage=stage, time=time.time(),
                    elapsed_seconds=time.time() - self.started, pid=os.getpid(), **fields))
        print(json.dumps(dict(stage=stage, **fields)), flush=True)

    def case(self, split, index, budget):
        # Reserve includes wrappers, instruction and full answer termination.
        return generate_case(split, index, budget, self.target_tokenizer,
                             task=TASKS[index % len(TASKS)], seed=self.args.seed, reserve=160)

    def synthetic_training_case(self, step):
        """Return the scheduled synthetic case and its explicit training budget."""
        cycle = self.args.training_budgets
        budget = cycle[step % len(cycle)]
        if self.args.training_index_policy == 'sequential':
            occurrence = step
        elif self.args.training_index_policy == 'per-budget':
            complete_cycles, offset = divmod(step, len(cycle))
            occurrence = complete_cycles * cycle.count(budget)
            occurrence += sum(value == budget for value in cycle[:offset])
        else:
            raise ValueError(f'unsupported training index policy: {self.args.training_index_policy}')
        case = self.case('train', self.args.calibration_cases + occurrence, budget)
        return case, budget

    def training_case_for_step(self, step):
        """Select one optimizer case without consuming skipped synthetic slots."""
        if self.args.natural_bundle and step % 2:
            cases = self.natural_cases('train')
            case = cases[(self.args.calibration_cases // 2 + step // 2) % len(cases)]
            return case, case['budget']
        synthetic_step = step // 2 if self.args.natural_bundle else step
        return self.synthetic_training_case(synthetic_step)

    def natural_cases(self, split):
        if not self.args.natural_bundle:
            raise ValueError('a frozen natural-data bundle is required')
        if split not in self._natural:
            root = Path(self.args.natural_bundle)
            raw = (root / f'{split}.json').read_bytes()
            manifest = self.manifest['natural_data_manifest']
            if hashlib.sha256(raw).hexdigest() != manifest['files'][f'{split}.json']['sha256']:
                raise ValueError('natural case file does not match the frozen manifest')
            self._natural[split] = json.loads(raw)
            if split == 'train':
                random.Random(self.args.seed + 100).shuffle(self._natural[split])
        return self._natural[split]

    def tokens(self, case, wrong=False):
        text = case['wrong_prefix'] if wrong else case['prefix']
        source_ids, source_offsets = encode_with_offsets(self.source_tokenizer, text)
        target_ids, target_offsets = encode_with_offsets(self.target_tokenizer, text)
        alignment = boundary_alignment(source_offsets, target_offsets)
        question = '\n\n' + case['suffix']
        if not case['task'].startswith('longbench'):
            question += '\nGive only the exact answer, with no explanation.'
        suffix = self.target_protocol.suffix(
            self.target_tokenizer.encode(question, add_special_tokens=False))
        source_prefix = self.source_protocol.prefix(source_ids)
        target_prefix = self.target_protocol.prefix(target_ids)
        if len(target_prefix) + len(suffix) + 64 > case['budget']:
            raise RuntimeError('actual target token stream exceeds declared total budget')
        if len(source_prefix) > int(self.source.config.max_position_embeddings):
            raise RuntimeError('source requires a separately declared RoPE configuration')
        return dict(source_prefix=source_prefix, target_prefix=target_prefix, suffix=suffix,
                    alignment=alignment, source_content=len(source_ids), target_content=len(target_ids),
                    source_positions=len(source_prefix), target_positions=len(target_prefix))

    def source_capture(self, tokens):
        full = self.source.capture(tokens['source_prefix'])
        return raw_slice(full, len(self.source_protocol.front))

    def translated(self, source_raw, tokens):
        mapped = self.mapper.translate(source_raw, tokens['alignment'],
                                       chunk_size=self.args.chunk_size, output_device='cuda:1')
        return raw_join(self.prologue_raw, mapped)

    def output(self, ids, ended, expected, first, lengths, elapsed, tokenizer=None):
        answer = (tokenizer or self.target_tokenizer).decode(ids, skip_special_tokens=True).strip()
        return dict(answer=answer, answer_ids=ids, ended=ended,
                    exact=normalized_answer(answer) == normalized_answer(expected),
                    expected=expected, forward_lengths=lengths,
                    first_token_id=int(first.argmax()), full_answer_ms=elapsed)

    @torch.no_grad()
    def decode(self, raw, suffix, expected):
        self.target.forward_lengths.clear()
        result, elapsed = timed(lambda: self.target.decode(raw, suffix, eos_ids=self.eos,
                                                          max_new_tokens=64))
        ids, ended, first = result
        return self.output(ids, ended, expected, first,
                           list(self.target.forward_lengths), elapsed), first

    @torch.no_grad()
    def evaluate_case(self, case, arms=('native', 'mapped'), latency=False):
        for device in range(2):
            torch.cuda.reset_peak_memory_stats(device)
        tokens, token_ms = timed(lambda: self.tokens(case))
        row = dict(id=case['id'], split=case['split'], task=case['task'], budget=case['budget'],
                   case_hash=digest(case), fact_positions=case.get('fact_positions', []),
                   document_sha256=case.get('document_sha256'), metadata=case.get('metadata'),
                   source_positions=tokens['source_positions'],
                   target_positions=tokens['target_positions'],
                   target_suffix_tokens=len(tokens['suffix']), tokenization_ms=token_ms, arms={})
        source_raw = None
        native_first = None
        if any(arm in arms for arm in ('mapped', 'zero', 'source')) or latency:
            source_raw, source_ms = timed(lambda: self.source_capture(tokens))
            row['source_prefill_ms'] = source_ms
        for arm in arms:
            if arm == 'native':
                output, native_first = self.decode(None, tokens['target_prefix'] + tokens['suffix'], case['answer'])
            elif arm == 'split-native':
                native_raw = self.target.capture(tokens['target_prefix'])
                output, split_first = self.decode(native_raw, tokens['suffix'], case['answer'])
                if native_first is not None:
                    output['native_first_max_abs'] = float((native_first - split_first).abs().max())
                    output['native_first_rms'] = float((native_first - split_first).square().mean().sqrt())
                    output['native_first_cosine'] = float(torch.nn.functional.cosine_similarity(
                                                         native_first[None], split_first[None]))
                del native_raw
            elif arm == 'mapped':
                mapped, row['translation_ms'] = timed(lambda: self.translated(source_raw, tokens))
                output, _ = self.decode(mapped, tokens['suffix'], case['answer'])
                output['receiver_context_prefill'] = False
                output['warm_full_answer_ms'] = token_ms + row['translation_ms'] + output['full_answer_ms']
                output['fresh_source_full_answer_ms'] = output['warm_full_answer_ms'] + row['source_prefill_ms']
                if max(output['forward_lengths']) > len(tokens['suffix']):
                    raise AssertionError('mapped arm performed an unexpected receiver prefix pass')
                del mapped
            elif arm == 'zero':
                zero = {kind: [torch.zeros_like(x) for x in xs] for kind, xs in source_raw.items()}
                zero_map = self.translated(zero, tokens)
                output, _ = self.decode(zero_map, tokens['suffix'], case['answer'])
                del zero, zero_map
            elif arm == 'wrong-source':
                wrong_tokens = self.tokens(case, wrong=True)
                wrong_raw = self.source_capture(wrong_tokens)
                wrong_map = self.translated(wrong_raw, wrong_tokens)
                output, _ = self.decode(wrong_map, wrong_tokens['suffix'], case['wrong_answer'])
                output['matches_original'] = normalized_answer(output['answer']) == normalized_answer(case['answer'])
                if case['task'].startswith('longbench'):
                    output['wrong_source'] = dict(case['wrong_source'],
                        source_positions=wrong_tokens['source_positions'],
                        target_positions=wrong_tokens['target_positions'])
                    output['control_type'] = 'unrelated_document_original_question'
                del wrong_raw, wrong_map
            elif arm == 'no-context':
                output, _ = self.decode(None, list(self.target_protocol.front) + tokens['suffix'], case['answer'])
            elif arm == 'source':
                question = '\n\n' + case['suffix']
                if not case['task'].startswith('longbench'):
                    question += '\nGive only the exact answer, with no explanation.'
                suffix = self.source_protocol.suffix(
                    self.source_tokenizer.encode(question, add_special_tokens=False))
                self.source.forward_lengths.clear()
                result, elapsed = timed(lambda: self.source.decode(
                    raw_join(self.source_prologue_raw, source_raw), suffix,
                    eos_ids=self.source_eos, max_new_tokens=64))
                ids, ended, first = result
                output = self.output(ids, ended, case['answer'], first,
                    list(self.source.forward_lengths), elapsed, tokenizer=self.source_tokenizer)
                output['fresh_source_full_answer_ms'] = row['source_prefill_ms'] + elapsed
                output['model'] = 'Qwen/Qwen3-8B'
            else:
                raise ValueError(f'unknown evaluation arm {arm}')
            if case['task'].startswith('longbench'):
                output['parsed_answer'] = parse_natural_answer(output['answer'])
                output['exact'] = output['parsed_answer'] == case['answer']
            row['arms'][arm] = output
            output['memory_allocated_after_arm'] = [torch.cuda.memory_allocated(i) for i in range(2)]
        if latency:
            # Warm: source text and augmented source cache already exist, but
            # target tokenization/alignment and every translator operation count.
            warm = []
            native = []
            memory = []
            for repeat in range(4):
                def warm_first():
                    refreshed = self.tokens(case)
                    transferred = self.translated(source_raw, refreshed)
                    return self.target.first_token(transferred, refreshed['suffix'])
                def native_first_token():
                    ids = self.target_protocol.prefix(self.target_tokenizer.encode(
                        case['prefix'], add_special_tokens=False)) + tokens['suffix']
                    return self.target.first_token(None, ids)
                functions = (('warm', warm_first), ('native', native_first_token))
                if repeat % 2:
                    functions = tuple(reversed(functions))
                times = {}
                for name, function in functions:
                    _, ms = timed(function)
                    times[name] = ms
                    memory.append(dict(repeat=repeat, arm=name,
                        allocated=[torch.cuda.memory_allocated(i) for i in range(2)],
                        reserved=[torch.cuda.memory_reserved(i) for i in range(2)]))
                if repeat:
                    warm.append(times['warm'])
                    native.append(times['native'])
            row['latency'] = dict(warm_handoff_ms=warm, native_receiver_ms=native,
                                  fresh_source_plus_warm_ms=[x + row['source_prefill_ms'] for x in warm],
                                  source_representation=self.manifest['source_representation'],
                                  warm_includes_tokenization=True,
                                  cache_cleanup_included=True, memory_after_calls=memory)
        row['peak_memory_allocated'] = [torch.cuda.max_memory_allocated(i) for i in range(2)]
        row['peak_memory_reserved'] = [torch.cuda.max_memory_reserved(i) for i in range(2)]
        return row

    def evaluate(self, split, count, budgets, arms, label, latency=False, start_index=0):
        if type(start_index) is not int or start_index < 0 or (start_index and
                (split != 'dev' or self.args.phase != 'evaluate')):
            raise ValueError('nonzero evaluation start index is restricted to evaluate DEV')
        rows = []
        for budget in budgets:
            for offset in range(count):
                index = start_index + offset
                case = self.case(split, index, budget)
                append_json(self.out / f'{label}-cases.jsonl', case)
                row = self.evaluate_case(case, arms=arms, latency=latency and offset < 8)
                append_json(self.out / f'{label}-rows.jsonl', row)
                rows.append(row)
                self.status(label, completed=len(rows), total=count * len(budgets),
                            budget=budget, case_id=case['id'],
                            exact={a: r['exact'] for a, r in row['arms'].items()})
        report = summarize(rows)
        atomic_json(self.out / f'{label}-summary.json', report)
        return report

    def evaluate_natural(self, split, count, budgets, arms, label):
        rows = []
        for budget in budgets:
            pool = [case for case in self.natural_cases(split) if case['budget'] == budget]
            selected = pool[:count]
            if len(selected) < count:
                raise ValueError(f'natural {split} at {budget}: only {len(selected)} cases, requested {count}')
            for index, case in enumerate(selected):
                if 'wrong-source' in arms:
                    suffix = self.target_protocol.suffix(self.target_tokenizer.encode(
                        '\n\n' + case['suffix'], add_special_tokens=False))
                    prefix_limit = budget - len(self.target_protocol.front) - len(suffix) - 64
                    case = select_natural_wrong_source_case(
                        case, pool[index + 1:] + pool[:index + 1],
                        max_target_prefix_tokens=prefix_limit)
                row = self.evaluate_case(case, arms=arms)
                append_json(self.out / f'{label}-rows.jsonl', row)
                rows.append(row)
                self.status(label, completed=len(rows), total=count * len(budgets),
                            case_id=case['id'], exact={a: x['exact'] for a, x in row['arms'].items()})
        report = summarize(rows)
        atomic_json(self.out / f'{label}-summary.json', report)
        return report

    def native_smoke(self):
        report = self.evaluate('dev', 12, [2048, 16384, 32768],
                              ('native', 'split-native', 'no-context'), 'native-smoke')
        failures = []
        for budget, summary in report.items():
            if summary['native']['accuracy'] < .95:
                failures.append(f'native contract failed at {budget}')
            if summary['native']['answers'] != summary['split-native']['answers']:
                failures.append(f'exact reconstructed cache differs at {budget}')
        atomic_json(self.out / 'native-smoke-gate.json', dict(passed=not failures, failures=failures))
        if failures:
            raise RuntimeError('; '.join(failures))
        self.status('complete', result='native smoke passed; not transfer success')

    def calibrate(self):
        captures = []
        for index in range(self.args.calibration_cases):
            budget = [2048, 4096, 8192, 16384, 32768][index % 5]
            case = self.case('train', index, budget)
            if self.args.natural_bundle and index % 2:
                cases = self.natural_cases('train')
                case = cases[(index // 2) % len(cases)]
                budget = case['budget']
            tokens = self.tokens(case)
            source = self.source_capture(tokens)
            target = raw_slice(self.target.capture(tokens['target_prefix']), len(self.target_protocol.front))
            generator = random.Random(self.args.seed + index)
            count = min(self.args.sample_tokens, len(tokens['alignment']))
            selected = sorted(generator.sample(range(len(tokens['alignment'])), count))
            aligned = [tokens['alignment'][i] for i in selected]
            captures.append(dict(source={k: [x[aligned].cpu() for x in v] for k, v in source.items()},
                                 target={k: [x[selected].cpu() for x in v] for k, v in target.items()}))
            append_json(self.out / 'calibration-cases.jsonl', dict(id=case['id'], case_hash=digest(case),
                        budget=budget, source_positions=tokens['source_positions'],
                        target_positions=tokens['target_positions'], sample_positions=selected))
            del source, target
            self.status('capture-calibration', completed=index + 1, total=self.args.calibration_cases)
        fit = self.mapper.fit_captures(captures, regularization=self.args.ridge,
                         callback=lambda row: self.status('ridge-fit', **row))
        atomic_json(self.out / 'ridge-fit.json', fit)
        del captures
        gc.collect()
        self.save_checkpoint('ridge.pt', step=0)
        self.status('complete', checkpoint='ridge.pt')

    def save_checkpoint(self, name, **metadata):
        destination = self.out / name
        temporary = destination.with_suffix('.tmp')
        torch.save(dict(state={k: v.detach().cpu() for k, v in self.mapper.state_dict().items()},
                        geometry=self.mapper.geometry, mode=self.args.mode,
                        source_revision=SOURCE_REVISION, target_revision=TARGET_REVISION,
                        metadata=metadata), temporary)
        temporary.replace(destination)
        atomic_json(destination.with_suffix('.json'), dict(name=name, metadata=metadata,
                    sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))

    def load_checkpoint(self):
        checkpoint = torch.load(self.args.checkpoint, map_location='cpu', weights_only=True)
        if (checkpoint['geometry'] != self.mapper.geometry or
                checkpoint['source_revision'] != SOURCE_REVISION or
                checkpoint['target_revision'] != TARGET_REVISION):
            raise RuntimeError('checkpoint model/geometry mismatch')
        if self.args.phase not in ('train', 'calibrate') and checkpoint['mode'] != self.args.mode:
            raise RuntimeError('evaluation mode differs from the saved checkpoint mode')
        self.mapper.load_state_dict(checkpoint['state'])
        self.mapper.training_policy(self.args.mode)
        self.manifest['loaded_checkpoint'] = dict(
            sha256=hashlib.sha256(Path(self.args.checkpoint).read_bytes()).hexdigest(),
            saved_mode=checkpoint['mode'], metadata=checkpoint.get('metadata'))
        atomic_json(self.out / 'manifest.json', self.manifest)

    def train(self):
        balanced = self.args.cache_loss_policy == 'norm-balanced'
        preflight = self.args.norm_balance_preflight
        if balanced:
            checkpoint_sha = hashlib.sha256(Path(self.args.checkpoint).read_bytes()).hexdigest()
            if checkpoint_sha != '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a':
                raise ValueError('norm-balanced v008 requires the preregistered initialization checkpoint')
        self.load_checkpoint()
        if balanced:
            frozen_audit({'source': self.source.wrapper, 'target': self.target.wrapper})
        if preflight:
            synchronize()
            for device in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device)
            preflight_started = time.perf_counter()
            self._preflight_started = preflight_started
        optimizer = torch.optim.AdamW([p for p in self.mapper.parameters() if p.requires_grad],
                                      lr=self.args.learning_rate, weight_decay=0.)
        best_score = (-1., -1.)
        best_step = -1
        for step in ([1] if preflight else range(self.args.steps + 1)):
            if not preflight and (step % self.args.evaluate_every == 0 or step == self.args.steps):
                report = self.evaluate('dev', self.args.dev_cases, [2048, 16384, 32768],
                                      ('native', 'mapped'), f'dev-step-{step:05d}')
                # Long-context quality is the task; short smoke quality only
                # breaks ties after the weakest long-context score improves.
                score = (min(report[str(b)]['mapped']['accuracy'] for b in (16384, 32768)),
                         sum(x['mapped']['accuracy'] for x in report.values()) / len(report))
                if not balanced and score > best_score:
                    best_score, best_step = score, step
                    self.save_checkpoint('best.pt', step=step, dev_score=score)
                self.save_checkpoint(f'step-{step:05d}.pt', step=step, dev_score=score)
                if balanced:
                    atomic_json(self.out / 'selection.json', dict(
                        policy='fixed-endpoint', selected_step=128,
                        checkpoint='step-00128.pt', final_set_used=False,
                        dev_outcomes_used_for_selection=False))
                else:
                    atomic_json(self.out / 'selection.json', dict(best_step=best_step, best_score=best_score,
                                checkpoint='best.pt', final_set_used=False))
            if step == self.args.steps:
                break
            # Distinct synthetic namespaces from calibration and all evaluation.
            case, budget = self.training_case_for_step(step)
            tokens = self.tokens(case)
            indexes, cache_supervision = cache_supervision_positions(
                self.args.cache_supervision_policy, len(self.target_protocol.front),
                tokens['target_prefix'], case=case, tokenizer=self.target_tokenizer)
            source = self.source_capture(tokens)
            native = self.target.capture(tokens['target_prefix'])
            answer = self.target_tokenizer.encode(case.get('supervised_answer', case['answer']),
                                                   add_special_tokens=False) + [self.answer_eos]
            with torch.no_grad():
                teacher = self.target.token_loss_logits(native, tokens['suffix'], answer)
            optimizer.zero_grad(set_to_none=True)
            mapped = self.translated(source, tokens)
            student = self.target.token_loss_logits(mapped, tokens['suffix'], answer)
            loss, metrics = supervised_objective(student, teacher, answer,
                                                kl_weight=1., ce_weight=.5)
            # Keep the behavioral correction near the receiver's real raw K/V.
            cache_loss = torch.zeros((), device='cuda:1')
            for kind in ('k', 'v'):
                for layer, (pred, truth) in enumerate(zip(mapped[kind], native[kind], strict=True)):
                    scale = self.mapper.maps[kind][layer].y_scale.to('cuda:1')
                    cache_loss = cache_loss + ((pred[indexes].float() - truth[indexes].float()) / scale).square().mean()
            cache_loss = cache_loss / (2 * len(self.target.layers))
            balance_record = None
            if balanced:
                behavior_loss = float(loss.detach())
                try:
                    coefficient, balance_record = balanced_weight(
                        loss, cache_loss, mapper=self.mapper, optimizer=optimizer, case=case)
                except Exception as error:
                    atomic_json(self.out / 'norm-balance-failure.json', dict(
                        step=step + 1, case_id=case['id'], case_hash=digest(case),
                        budget=budget, cache_supervision=cache_supervision,
                        error=f'{type(error).__name__}: {error}'))
                    raise
                append_json(self.out / 'norm-balance-probes.jsonl', dict(
                    step=step + 1, case_id=case['id'], case_hash=digest(case), budget=budget,
                    behavior_loss=behavior_loss, cache_loss=float(cache_loss.detach()),
                    cache_supervision=cache_supervision, norm_balance=balance_record))
                loss = loss + coefficient * cache_loss
            else:
                loss = loss + .05 * cache_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training objective')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.mapper.parameters(), 1.)
            if balanced:
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError('nonfinite final gradient norm; optimizer step refused')
                lm_audit = frozen_audit({'source': self.source.wrapper, 'target': self.target.wrapper})
            optimizer.step()
            row = dict(step=step + 1, case_id=case['id'], case_hash=digest(case), budget=budget,
                       loss=float(loss.detach()), cache_loss=float(cache_loss.detach()),
                       gradient_norm=float(norm), cache_supervision=cache_supervision, **metrics)
            if balanced:
                row.update(norm_balance=balance_record, behavior_loss=behavior_loss, frozen_lms=lm_audit,
                           training_schedule_step_index=step,
                           execution='throwaway-preflight' if preflight else 'training')
            append_json(self.out / 'training.jsonl', row)
            self.status('training', **row)
            del source, native, teacher, mapped, student, loss, cache_loss
        if preflight:
            synchronize()
            atomic_json(self.out / 'preflight.json', dict(
                passed=True, train_cases=1, dev_cases=0, checkpoint_saved=False,
                training_schedule_step_index=1, executed_optimizer_updates=1,
                promotable=False, initialization_sha256=checkpoint_sha,
                elapsed_seconds=time.perf_counter() - preflight_started,
                memory=[dict(device=i, peak_allocated_bytes=torch.cuda.max_memory_allocated(i),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(i))
                        for i in range(torch.cuda.device_count())],
                row=row))
            self.status('complete', result='throwaway TRAIN preflight only; state must not be promoted')
        elif balanced:
            self.status('complete', selected_step=128, checkpoint='step-00128.pt',
                        result='fixed endpoint development complete; fresh final still required')
        else:
            self.status('complete', best_step=best_step, best_dev_score=best_score,
                        result='development complete; fresh final still required')


def summarize(rows):
    report = {}
    for budget in sorted({row['budget'] for row in rows}):
        selected = [row for row in rows if row['budget'] == budget]
        report[str(budget)] = {}
        for arm in selected[0]['arms']:
            outputs = [row['arms'][arm] for row in selected]
            report[str(budget)][arm] = dict(count=len(outputs),
                correct=sum(x['exact'] for x in outputs),
                accuracy=sum(x['exact'] for x in outputs) / len(outputs),
                terminated=sum(x['ended'] for x in outputs),
                answers=[x['answer_ids'] for x in outputs])
    return report


def _positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('native-smoke', 'calibrate', 'train', 'evaluate',
                                        'natural-native', 'evaluate-natural'))
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--natural-bundle')
    parser.add_argument('--mode', choices=('affine', 'residual', 'joint'), default='affine')
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261007)
    parser.add_argument('--chunk-size', type=int, default=2048)
    parser.add_argument('--ridge', type=float, default=.01)
    parser.add_argument('--calibration-cases', type=int, default=60)
    parser.add_argument('--sample-tokens', type=int, default=512)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--evaluate-every', type=int, default=64)
    parser.add_argument('--dev-cases', type=int, default=12)
    parser.add_argument('--split', choices=('dev', 'final'), default='dev')
    parser.add_argument('--cases', type=int, default=64)
    parser.add_argument('--budgets', type=int, nargs='+', default=[16384, 32768])
    parser.add_argument('--training-budgets', type=_positive_int, nargs='+')
    parser.add_argument('--training-index-policy', choices=('sequential', 'per-budget'))
    parser.add_argument('--cache-supervision-policy', choices=('uniform', 'fact-mixed'), default='uniform')
    parser.add_argument('--evaluation-start-index', type=int, default=0)
    parser.add_argument('--cache-loss-policy', choices=('fixed', 'norm-balanced'), default='fixed')
    parser.add_argument('--norm-balance-preflight', action='store_true')
    args = parser.parse_args(argv)
    if args.cache_supervision_policy != 'uniform' and (args.phase != 'train' or args.natural_bundle):
        parser.error('fact-mixed cache supervision is restricted to synthetic train without --natural-bundle')
    if args.evaluation_start_index < 0 or (args.evaluation_start_index and
                                          (args.phase != 'evaluate' or args.split != 'dev')):
        parser.error('nonzero --evaluation-start-index is valid only for evaluate --split dev')
    if args.phase != 'train' and (
            args.training_budgets is not None or args.training_index_policy is not None):
        parser.error('--training-budgets and --training-index-policy are valid only for train')
    if args.phase == 'train' and args.training_budgets is None:
        args.training_budgets = list(DEFAULT_TRAINING_BUDGETS)
    if args.phase == 'train' and args.training_index_policy is None:
        args.training_index_policy = 'sequential'
    if args.norm_balance_preflight and args.cache_loss_policy != 'norm-balanced':
        parser.error('--norm-balance-preflight requires --cache-loss-policy norm-balanced')
    if args.cache_loss_policy == 'norm-balanced':
        fixed = dict(phase='train', split='dev', natural_bundle=None, mode='joint', rank=64,
                     seed=20261016, chunk_size=512, calibration_cases=188,
                     steps=128, learning_rate=3e-6, evaluate_every=32, dev_cases=12,
                     training_budgets=[16384, 32768], training_index_policy='per-budget',
                     cache_supervision_policy='fact-mixed')
        mismatches = [name for name, expected in fixed.items() if getattr(args, name) != expected]
        if mismatches or not args.checkpoint:
            parser.error('norm-balanced v008 requires its fixed TRAIN configuration and checkpoint; '
                         f'mismatched fields: {mismatches}')
    return args


def main(argv=None):
    args = parse_args(argv)
    experiment = None
    try:
        experiment = Experiment(args)
        if args.phase == 'native-smoke':
            experiment.native_smoke()
        elif args.phase == 'calibrate':
            experiment.calibrate()
        elif args.phase == 'train':
            experiment.train()
        elif args.phase in ('natural-native', 'evaluate-natural'):
            if args.phase == 'natural-native':
                arms = ('native', 'split-native', 'no-context')
            else:
                experiment.load_checkpoint()
                arms = ('native', 'mapped', 'zero', 'wrong-source', 'no-context', 'source')
            experiment.evaluate_natural(args.split, args.cases, args.budgets,
                                        arms, f'natural-{args.split}')
            experiment.status('complete', result='natural evaluation recorded; independent gates required')
        else:
            experiment.load_checkpoint()
            experiment.evaluate(args.split, args.cases, args.budgets,
                                ('native', 'split-native', 'mapped', 'zero', 'wrong-source', 'no-context', 'source'),
                                args.split, latency=True, start_index=args.evaluation_start_index)
            experiment.status('complete', result='evaluation recorded; independent gates required')
    except BaseException:
        if experiment is not None:
            if args.norm_balance_preflight and hasattr(experiment, '_preflight_started'):
                atomic_json(experiment.out / 'preflight-failure.json', dict(
                    passed=False, promotable=False, checkpoint_saved=False,
                    elapsed_seconds_unsynchronized=time.perf_counter() - experiment._preflight_started,
                    memory=[dict(device=i, peak_allocated_bytes=torch.cuda.max_memory_allocated(i),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(i))
                            for i in range(torch.cuda.device_count())],
                    error=traceback.format_exc()))
            experiment.status('failed', error=traceback.format_exc())
        else:
            path = Path(args.output)
            if path.exists():
                atomic_json(path / 'failure.json', dict(error=traceback.format_exc(), time=time.time()))
        raise


if __name__ == '__main__':
    main()
