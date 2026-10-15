"""Privileged target-cache collision intervention; no loaders, fitting or admission."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import time
import traceback

import torch

PLAN_SHA = '2ef028ff0e0b463518acbe8783ad775fdbcd7ad106e47b7cab3b75951f13ea6c'
DESIGN_SHA = 'd17c031e19c4f9ba315cc25d7e333937bd8a221903f2ee0029c54e76a1b58857'
NATIVE_HELPER_SHA = '104d54068a411498d74881128f68eb923040872f724db3dbf1f901e9db599b71'
HARNESS_SHA = 'b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65'
MAX_ARTIFACT_BYTES = 16 * 1024**3
MAX_GPU_ALLOCATED = 65 * 1024**3
ARMS = ('full-native', 'reconstructed-native', 'collision-projected-native')


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ArtifactBudget:
    """One writer, cumulative existing bytes across the caller's entire panel root."""
    def __init__(self, root, limit=MAX_ARTIFACT_BYTES):
        self.root = Path(root).resolve()
        self.limit = limit
        self.used = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        self.check(0)

    def check(self, extra):
        if self.used + extra > self.limit:
            raise RuntimeError('retained artifact byte limit exceeded')

    def save(self, path, value, tensor=False):
        path = Path(path)
        require(path.resolve().is_relative_to(self.root), 'artifact escapes panel root')
        budget = self
        with path.open('xb') as stream:
            class Writer:
                def write(self, data):
                    budget.check(len(data))
                    size = stream.write(data)
                    budget.used += size
                    return size

                def flush(self):
                    stream.flush()

            writer = Writer()
            if tensor:
                torch.save(value, writer)
            else:
                writer.write((json.dumps(value, indent=2, allow_nan=False) + '\n').encode())
            writer.flush()
        return dict(path=str(path.relative_to(self.root)), sha256=sha_file(path), bytes=path.stat().st_size)


def collision_groups(alignment, front_length, prefix_length, source_content):
    require(type(front_length) is int and 0 <= front_length < prefix_length, 'invalid prologue length')
    require(type(source_content) is int and source_content > 0, 'invalid source content length')
    require(isinstance(alignment, list) and len(alignment) == prefix_length - front_length, 'content alignment length mismatch')
    require(all(type(x) is int and 0 <= x < source_content for x in alignment), 'alignment outside source content')
    require(all(a <= b for a, b in zip(alignment, alignment[1:])), 'alignment must be monotone')
    groups = []
    for position, source in enumerate(alignment, front_length):
        if not groups or groups[-1]['source_index'] != source:
            groups.append(dict(source_index=source, positions=[]))
        groups[-1]['positions'].append(position)
    return groups


def projection(raw, groups, front_length, *, sink, native_helper, fact_token_positions):
    """Contiguous group FP32 means; only collision rows are assigned/cast to BF16."""
    lengths = [len(g['positions']) for g in groups]
    collision_indices = [i for i, n in enumerate(lengths) if n > 1]
    positions = [p for i in collision_indices for p in groups[i]['positions']]
    receipt = dict(groups=[dict(g, size=len(g['positions']), fact_positions=sorted(set(g['positions']) & set(fact_token_positions)))
                          for g in groups], collision_group_indices=collision_indices,
                   collision_target_positions=positions, prologue_length=front_length)
    sink('collision-map.json', receipt, False)
    projected = {'k': [], 'v': []}
    metrics = []
    for kind in ('k', 'v'):
        for layer, original in enumerate(raw[kind]):
            require(original.ndim == 2 and original.dtype == torch.bfloat16, 'raw projections must be token/channel BF16')
            require(original.shape[0] == front_length + sum(lengths), 'raw projection/alignment mismatch')
            require(bool(torch.isfinite(original).all()), 'nonfinite raw projections')
            output = original.clone()
            content = original[front_length:].float()
            sizes = torch.tensor(lengths, device=original.device, dtype=torch.long)
            means = torch.segment_reduce(content, reduce='mean', lengths=sizes)
            group_index = torch.repeat_interleave(torch.arange(len(groups), device=original.device), sizes)
            collision_mask = sizes[group_index] > 1
            output[front_length:][collision_mask] = means[group_index[collision_mask]].to(original.dtype)
            unchanged = torch.cat((torch.ones(front_length, dtype=torch.bool, device=original.device), ~collision_mask))
            require(torch.equal(output[unchanged], original[unchanged]), 'prologue/singleton mutation')
            require(bool(torch.isfinite(output).all()), 'nonfinite projected rows')
            # Retain native collision rows and FP32 means per layer/channel for offline recomputation.
            tensor_receipt = sink(f'{kind}-layer-{layer:03d}-collision.pt', dict(
                native_rows=original[positions].detach().cpu(),
                means_fp32=means[collision_indices].detach().cpu(),
                means_bf16=means[collision_indices].to(original.dtype).detach().cpu(),
                group_indices=torch.tensor(collision_indices, dtype=torch.long),
                target_positions=torch.tensor(positions, dtype=torch.long)), True)
            metrics.append(dict(kind=kind, layer=layer, unchanged_noncollisions=True,
                                **native_helper.tensor_difference(original, output), artifact=tensor_receipt))
            projected[kind].append(output)
            del content, means, group_index, collision_mask, sizes, unchanged
    return projected, dict(map=receipt, per_layer=metrics)


def actual_trace(lm, harness_helper):
    class Trace(harness_helper.ForwardTrace):
        def before(self, module, args, kwargs):
            super().before(module, args, kwargs)
            for field in ('cache_position', 'position_ids'):
                tensor = kwargs.get(field)
                self.active[-1][field + '_actual'] = None if tensor is None else tensor.detach().cpu().tolist()

        def rotary(self, module, args, kwargs):
            super().rotary(module, args, kwargs)
            value = kwargs.get('position_ids', args[1] if len(args) > 1 else None)
            record = self.active[-1]['rotary_positions'][-1] if self.active else self.events[-1]['positions']
            record['actual'] = value.detach().cpu().tolist()
    return Trace(lm)



def position_consistency(events):
    """Compare captured vectors with actual observed input/cache lengths."""
    failures = []
    def flattened(values):
        if values is None:
            return None
        if values and isinstance(values[0], list):
            return [x for row in values for x in row]
        return values
    for number, event in enumerate(events):
        if event['kind'] == 'decoder':
            start, length = event['cache_before'], event['input_length']
            expected = list(range(start, start + length))
            valid = (event.get('returned') is True and event.get('use_cache') is True
                     and event.get('cache_after') == start + length
                     and flattened(event.get('cache_position_actual')) == expected
                     and flattened(event.get('position_ids_actual')) == expected
                     and event.get('rotary_positions')
                     and all(flattened(p.get('actual')) == expected for p in event['rotary_positions']))
            if not valid:
                failures.append(number)
        elif event['kind'] == 'cache_rope':
            record = event['positions']
            if flattened(record.get('actual')) != list(range(record['count'])):
                failures.append(number)
        else:
            failures.append(number)
    return dict(passed=not failures, invalid_events=failures)


def compact_trace(value):
    """Keep observed scalar summaries/hashes; full vectors live in one bound artifact."""
    if isinstance(value, dict):
        return {key: compact_trace(child) for key, child in value.items()
                if key != 'actual' and not key.endswith('_actual')}
    if isinstance(value, list):
        return [compact_trace(child) for child in value]
    return value


def check_peak(lm):
    if lm.device.type != 'cuda':
        return dict(device=str(lm.device), peak_allocated_bytes=0, peak_reserved_bytes=0, cpu_fixture=True)
    torch.cuda.synchronize(lm.device)
    allocated = torch.cuda.max_memory_allocated(lm.device)
    require(allocated <= MAX_GPU_ALLOCATED, 'per-device peak allocated memory exceeded65GiB')
    return dict(device=str(lm.device), peak_allocated_bytes=allocated,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(lm.device))


def greedy(lm, logits, cache, eos_ids, *, check):
    tokens, ended = [], False
    for _ in range(64):
        token = int(logits[0, -1].argmax())
        tokens.append(token)
        if token in eos_ids:
            ended = True
            break
        logits, cache = lm.forward([token], cache)
        check()
    return tokens, ended


def validate_inputs(inputs):
    design_path = Path(__file__).with_name('design.json')
    require(sha_file(design_path) == DESIGN_SHA, 'diagnostic design changed')
    design = json.loads(design_path.read_text())
    expected = next((c for c in design['cases'] if c['id'] == inputs.get('case_id')), None)
    require(expected is not None and all(inputs.get(k) == expected[k] for k in ('budget', 'task', 'case_sha256')), 'case outside frozen panel')
    require(type(inputs.get('repeat')) is int and inputs['repeat'] in (0, 1), 'repeat must be0 or1')
    for key in ('prefix_ids', 'suffix_ids', 'answer_ids', 'eos_ids'):
        value = inputs.get(key)
        require(isinstance(value, list) and value and all(type(x) is int and x >= 0 for x in value), 'nonempty integer IDs required: ' + key)
    require(not any(x in inputs['eos_ids'] for x in inputs['answer_ids']), 'answer_ids must exclude EOS')
    require(len(inputs['prefix_ids']) + len(inputs['suffix_ids']) + 64 <= inputs['budget'], 'target token budget exceeded')
    facts = inputs.get('fact_token_positions')
    require(isinstance(facts, list) and all(type(x) is int and inputs['front_length'] <= x < len(inputs['prefix_ids']) for x in facts), 'fact token positions must be absolute content coordinates')
    return collision_groups(inputs['alignment'], inputs['front_length'], len(inputs['prefix_ids']), inputs['source_content'])


def validate_helpers(native_helper, harness_helper):
    require(sha_file(native_helper.__file__) == NATIVE_HELPER_SHA and sha_file(harness_helper.__file__) == HARNESS_SHA, 'reviewed diagnostic helper changed')


@torch.no_grad()
def run_case(lm, inputs, output_directory, *, native_helper, harness_helper, decode_and_score, artifact_root=None):
    """One fixed case/repeat; expected answer IDs exclude EOS (first EOS appended here).

    artifact_root must be the shared panel root to enforce cumulative16GiB retention.
    decode_and_score(ids) supplies original tokenizer text and unchanged exact score.
    """
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    writer = ArtifactBudget(artifact_root or output.parent)
    def sink(name, value, tensor=False):
        return writer.save(output / name, value, tensor)
    result = dict(case_id=inputs.get('case_id'), repeat=inputs.get('repeat'), status='running',
                  arms={}, diagnostic_only=True, privileged_target_intervention=True,
                  scientific_success=False, source_model_loaded=False, training_updates=0)
    trace = None
    try:
        validate_helpers(native_helper, harness_helper)
        groups = validate_inputs(inputs)
        result.update(budget=inputs['budget'], task=inputs['task'], case_sha256=inputs['case_sha256'],
                      frozen_before=harness_helper.frozen_evidence(lm))
        require(not any(p.grad is not None for p in lm.wrapper.parameters()), 'frozen receiver has gradients')
        prefix, suffix = inputs['prefix_ids'], inputs['suffix_ids']
        expected_tokens = inputs['answer_ids'] + [inputs['eos_ids'][0]]
        result['forced_expected_token_ids'] = expected_tokens
        sink('inputs.json', inputs)
        trace = actual_trace(lm, harness_helper)
        if lm.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(lm.device)
        vectors = {}
        raw = None
        projected = None
        for arm in ARMS:
            trace.reset()
            lm.forward_lengths.clear()
            start = time.perf_counter()
            if arm == 'full-native':
                first, active = lm.forward(prefix + suffix)
            else:
                if arm == 'reconstructed-native':
                    raw, genuine = native_helper.native_prefix_with_raw(lm, prefix)
                    rebuilt = lm.cache(raw)
                    result['genuine_vs_reconstructed_cache'] = native_helper.cache_difference(genuine, rebuilt)
                    sink('native-cache-comparison.json', result['genuine_vs_reconstructed_cache'])
                    del genuine
                    active = rebuilt
                    del rebuilt
                else:
                    projected, metrics = projection(raw, groups, inputs['front_length'], sink=sink,
                        native_helper=native_helper, fact_token_positions=inputs['fact_token_positions'])
                    result['projection'] = metrics
                    sink('projection-metrics.json', metrics)
                    del raw
                    raw = None
                    active = lm.cache(projected)
                    del projected
                    projected = None
                check_peak(lm)
                first, active = lm.forward(suffix, active)
            check_peak(lm)
            # Copy the post-prompt cache for forced history; greedy sees no answer tokens.
            forced_cache = native_helper.independent_cache(active, lm.config)
            first_cpu = first[0, -1].detach().float().cpu().clone()
            first_ref = sink(arm + '-first-logits.pt', first_cpu, True)
            tokens, ended = greedy(lm, first, active, inputs['eos_ids'], check=lambda: check_peak(lm))
            del active
            greedy_trace = list(trace.events)
            greedy_lengths = list(lm.forward_lengths)
            trace.reset()
            lm.forward_lengths.clear()
            forced = native_helper.forced_trajectory(lm, first, forced_cache, expected_tokens[:-1])
            del first, forced_cache
            require(len(forced) == len(expected_tokens), 'forced trajectory length mismatch')
            check_peak(lm)
            values = torch.stack(forced)
            require(bool(torch.isfinite(values).all()), 'nonfinite forced logits')
            forced_ref = sink(arm + '-forced-logits.pt', values, True)
            forced_trace = list(trace.events)
            greedy_position_integrity = position_consistency(greedy_trace)
            forced_position_integrity = position_consistency(forced_trace)
            actual_trace_ref = sink(arm + '-actual-trace.pt',
                dict(greedy=greedy_trace, forced=forced_trace), True)
            text_score = decode_and_score(tokens)
            require(isinstance(text_score.get('text'), str) and type(text_score.get('exact')) is bool, 'decoder/scorer callback must supply text and boolean exact')
            row = dict(token_ids=tokens, ended=ended, generation_error=None, **text_score,
                first_logits=first_ref, forced_logits=forced_ref, forced_expected_token_ids=expected_tokens,
                forced_token_logprob=values.log_softmax(-1)[torch.arange(len(expected_tokens)), expected_tokens].tolist(),
                greedy_forward_lengths=greedy_lengths, forced_forward_lengths=list(lm.forward_lengths),
                greedy_trace=compact_trace(greedy_trace), forced_trace=compact_trace(forced_trace),
                actual_trace=actual_trace_ref, actual_trace_format='torch-save-greedy-forced-events-v1',
                greedy_position_integrity=greedy_position_integrity,
                forced_position_integrity=forced_position_integrity,
                elapsed_seconds=time.perf_counter() - start, memory=check_peak(lm))
            initial_lengths = ([len(prefix) + len(suffix)] if arm == 'full-native' else
                               [len(prefix), len(suffix)] if arm == 'reconstructed-native' else [len(suffix)])
            expected_greedy = initial_lengths + [1] * (len(tokens) - int(ended))
            row['forward_length_integrity'] = dict(passed=greedy_lengths == expected_greedy
                and row['forced_forward_lengths'] == [1] * len(inputs['answer_ids']),
                expected_greedy=expected_greedy, expected_forced=[1] * len(inputs['answer_ids']))
            sink(arm + '-metrics.json', row)
            result['arms'][arm] = row
            vectors[arm] = (first_cpu, values)
            del forced
            gc.collect()
        result['native_integrity'] = harness_helper.reconstruction(result['arms'][ARMS[0]], result['arms'][ARMS[1]],
            vectors[ARMS[0]][0], vectors[ARMS[1]][0])
        result['logit_comparisons'] = {a + '__' + b: [dict(expected_token_index=i, **native_helper.tensor_difference(x, y))
            for i, (x, y) in enumerate(zip(vectors[a][1], vectors[b][1], strict=True))]
            for a, b in [(ARMS[0], ARMS[1]), (ARMS[1], ARMS[2])]}
        result['position_integrity'] = dict(passed=all(row[key]['passed'] for row in result['arms'].values()
            for key in ('greedy_position_integrity', 'forced_position_integrity', 'forward_length_integrity')))
        result['frozen_after'] = harness_helper.frozen_evidence(lm)
        require(result['frozen_before'] == result['frozen_after'] and not any(p.grad is not None for p in lm.wrapper.parameters()), 'frozen receiver state changed')
        result.update(status='complete', memory=check_peak(lm), retained_artifact_bytes_before_summary=writer.used)
        sink('metrics.json', result)
        return result
    except BaseException:
        result.update(status='failed', error=traceback.format_exc())
        try:
            sink('failure.json', result)
        except Exception:
            pass
        raise
    finally:
        if trace is not None:
            trace.close()
        gc.collect()
