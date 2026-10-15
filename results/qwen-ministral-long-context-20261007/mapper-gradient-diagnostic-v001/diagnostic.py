"""Read-only gradient attribution; no optimizer, parameter .grad, or checkpoints.

The caller supplies an initialized, hash-bound v007 Experiment. GPU admission and
model/file admission belong to the operator, not this library.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

TERMS = ('kl', 'ce', 'cache_uniform', 'cache_fact', 'combined_uniform', 'combined_fact')
WEIGHTS = {'kl': 1.0, 'ce': 0.5, 'cache': 0.05}
CHECKPOINT_SHA = '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a'


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def state_digest(module):
    """At most one state tensor copied to CPU at a time, including buffers."""
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(data).cast('B'))
    return digest.hexdigest()


def group_name(name):
    # Record k/v, layer, and parameter type independently, retaining raw names.
    parts = name.split('.')
    if len(parts) != 5 or parts[0] != 'maps' or parts[1] not in ('k', 'v'):
        raise ValueError(f'unrecognized mapper parameter: {name}')
    return '.'.join(parts[:3]), '.'.join(parts[3:]), parts[1]


def pair_stats(left, right):
    """FP64 block reductions avoid concatenating or duplicating full gradients."""
    aa = bb = ab = delta = 0.0
    for a, b in zip(left, right, strict=True):
        if a.shape != b.shape:
            raise ValueError('gradient shapes differ')
        for x, y in zip(a.reshape(-1).split(65536), b.reshape(-1).split(65536), strict=True):
            x, y = x.double(), y.double()
            aa += float(torch.dot(x, x))
            bb += float(torch.dot(y, y))
            ab += float(torch.dot(x, y))
            delta += float(torch.dot(x - y, x - y))
    if not all(math.isfinite(x) for x in (aa, bb, ab, delta)):
        raise FloatingPointError('nonfinite gradient statistics')
    return {'left_norm': math.sqrt(aa), 'right_norm': math.sqrt(bb), 'dot': ab,
            'cosine': ab / math.sqrt(aa * bb) if aa > 0 and bb > 0 else None,
            'difference_norm': math.sqrt(delta),
            'relative_change': math.sqrt(delta / aa) if aa > 0 else None,
            'zero_vector': aa == 0 or bb == 0}


def summarize_gradients(named_parameters, gradients):
    names = [name for name, _ in named_parameters]
    groups = {'whole_mapper': list(range(len(names)))}
    for index, name in enumerate(names):
        layer, kind, side = group_name(name)
        for label in (f'layer:{layer}', f'parameter_type:{kind}', f'side:{side}'):
            groups.setdefault(label, []).append(index)
    # Compute each parameter pair once, then aggregate sufficient statistics.
    # This avoids rereading large gradient sets once per overlapping group.
    pairs = list(itertools.combinations(gradients, 2))
    per_parameter = []
    for index in range(len(names)):
        per_parameter.append({(a, b): pair_stats([gradients[a][index]], [gradients[b][index]])
                              for a, b in pairs})
    result = {}
    for group, indices in groups.items():
        comparisons = {}
        for a, b in pairs:
            stats = [per_parameter[i][a, b] for i in indices]
            aa = math.fsum(v['left_norm'] ** 2 for v in stats)
            bb = math.fsum(v['right_norm'] ** 2 for v in stats)
            ab = math.fsum(v['dot'] for v in stats)
            delta = math.fsum(v['difference_norm'] ** 2 for v in stats)
            comparisons[f'{a}__{b}'] = {
                'left_norm': math.sqrt(aa), 'right_norm': math.sqrt(bb), 'dot': ab,
                'cosine': ab / math.sqrt(aa * bb) if aa > 0 and bb > 0 else None,
                'difference_norm': math.sqrt(delta),
                'relative_change': math.sqrt(delta / aa) if aa > 0 else None,
                'zero_vector': aa == 0 or bb == 0}
        result[group] = comparisons
    return result


def gradients_and_clipping(losses, parameters):
    """Differentiate actual combined losses (BF16 rounding forbids inferring sums).

    Six VJP passes retain one forward graph. Offload each result before the next
    pass. Detached holders invoke the same torch clip_grad_norm_(..., 1.) as v007
    on the original device/dtype, without touching parameter .grad fields.
    """
    raw, clipped, clipping = {}, {}, {}
    for index, term in enumerate(TERMS):
        values = torch.autograd.grad(losses[term], parameters,
                                     retain_graph=index < len(TERMS) - 1,
                                     allow_unused=False)
        if any(not bool(torch.isfinite(g).all()) for g in values):
            raise FloatingPointError(f'nonfinite gradient: {term}')
        raw[term] = [g.detach().to('cpu', copy=True) for g in values]
        if term.startswith('combined_'):
            norm = torch.nn.utils.clip_grad_norm_([SimpleNamespace(grad=g) for g in values], 1.)
            clipped[term] = [g.detach().to('cpu', copy=True) for g in values]
            clipping[term] = {'original_device_norm': float(norm), 'max_norm': 1.0,
                              'implementation': 'torch.nn.utils.clip_grad_norm_ default norm_type=2, foreach=None'}
        del values
    return raw, clipped, clipping


def cache_objective(experiment, mapped, native, indexes):
    loss = torch.zeros((), device=experiment.target.device)
    for kind in ('k', 'v'):
        for layer, (pred, truth) in enumerate(zip(mapped[kind], native[kind], strict=True)):
            scale = experiment.mapper.maps[kind][layer].y_scale.to(experiment.target.device)
            loss = loss + ((pred[indexes].float() - truth[indexes].float()) / scale).square().mean()
    return loss / (2 * len(experiment.target.layers))


def fact_proxy(case):
    if case.get('split') != 'dev':
        raise ValueError('only original DEV cases permitted')
    proxy = dict(case, split='train')
    assert [key for key in case if case[key] != proxy[key]] == ['split']
    return proxy, {'original_case_hash': digest_json(case), 'sampling_proxy_hash': digest_json(proxy),
                   'changed_fields': {'split': {'original': 'dev', 'sampling_only': 'train'}},
                   'purpose': 'unchanged production helper train-only guard; no training/update'}


def frozen_audit(experiment):
    result = {}
    for name in ('source', 'target'):
        wrapper = getattr(experiment, name).wrapper
        params = list(wrapper.parameters())
        row = {'training': wrapper.training, 'trainable_parameters': sum(p.numel() for p in params if p.requires_grad),
               'populated_gradients': sum(p.grad is not None for p in params),
               'versions': [p._version for p in params]}
        if row['training'] or row['trainable_parameters'] or row['populated_gradients']:
            raise RuntimeError('language model not frozen')
        result[name] = row
    return result


def validate_protocol(protocol):
    if protocol['checkpoint_sha256'] != CHECKPOINT_SHA or protocol['objective_weights'] != WEIGHTS:
        raise ValueError('wrong checkpoint/objective')
    for key, expected in [('seed', 20261016), ('chunk_size', 512), ('rank', 64), ('mode', 'joint'), ('clip_max_norm', 1.0)]:
        if protocol[key] != expected:
            raise ValueError(f'wrong fixed configuration: {key}')
    cases = protocol['cases']
    if len(cases) != 12 or {(x['budget'], x['index']) for x in cases} != {(b, i) for b in (16384, 32768) for i in range(12, 18)}:
        raise ValueError('wrong fixed case panel')
    for case in cases:
        if case['task'] != ('lookup', 'composition', 'prose')[case['index'] % 3] or not case['id'].startswith('dev-'):
            raise ValueError('wrong DEV task identity')


def classify(rows):
    """Root preregistered attribution label, never a campaign success gate."""
    if len(rows) != 12 or {(r['budget'], r['index']) for r in rows} != {(b, i) for b in (16384, 32768) for i in range(12, 18)}:
        raise ValueError('incomplete attribution panel')
    results = {}
    for budget in (16384, 32768):
        for task in ('lookup', 'composition'):
            selected = [r for r in rows if r['budget'] == budget and r['task'] == task]
            if len(selected) != 2:
                raise ValueError('incomplete task/budget cell')
            cell = {}
            for phase in ('raw', 'clipped'):
                values = [r[f'{phase}_gradient_comparisons']['whole_mapper']['combined_uniform__combined_fact'] for r in selected]
                valid = all(v['relative_change'] is not None and v['cosine'] is not None for v in values)
                relative = statistics.median(v['relative_change'] for v in values) if valid else None
                cosine = statistics.median(v['cosine'] for v in values) if valid else None
                cell[phase] = {'median_relative_change': relative, 'median_cosine': cosine,
                               'small_perturbation_criterion_met': valid and relative <= .05 and cosine >= .999}
            results[f'{budget}:{task}'] = cell
    return {'cells': results, 'small_perturbation': all(v['small_perturbation_criterion_met'] for c in results.values() for v in c.values()),
            'all_12_cases_retained': True, 'scientific_success': False,
            'interpretation': 'development gradient attribution only; campaign gates unchanged'}


def run(experiment, production_module, protocol, output, preflight_rows):
    """Library entry after operator hash/model/admission checks; no initialization."""
    validate_protocol(protocol)
    args = experiment.args
    for key in ('seed', 'chunk_size', 'rank', 'mode'):
        if getattr(args, key) != protocol[key]:
            raise ValueError(f'experiment config differs: {key}')
    if args.natural_bundle or sha_file(args.checkpoint) != CHECKPOINT_SHA:
        raise ValueError('wrong checkpoint or data')
    if experiment.manifest['loaded_checkpoint']['sha256'] != CHECKPOINT_SHA:
        raise ValueError('checkpoint not loaded')
    source_dir = Path(production_module.__file__).resolve().parent
    for name, expected in protocol['source_files'].items():
        if sha_file(source_dir / name) != expected:
            raise ValueError(f'production source changed: {name}')
    if len(preflight_rows) != 12:
        raise ValueError('incomplete CPU preflight')
    output = Path(output)
    output.mkdir(exist_ok=False)
    mapper_before = state_digest(experiment.mapper)
    frozen_before = frozen_audit(experiment)
    params = list(experiment.mapper.named_parameters())
    if any(not p.requires_grad or p.grad is not None for _, p in params):
        raise ValueError('joint mapper requires all parameters active and no existing gradients')
    rows = []
    for expected in protocol['cases']:
        started = time.monotonic()
        for device in (0, 1):
            torch.cuda.reset_peak_memory_stats(device)
        case = experiment.case('dev', expected['index'], expected['budget'])
        if case['id'] != expected['id'] or digest_json(case) != expected['case_hash']:
            raise ValueError('DEV identity differs from bound previous evaluation')
        tokens = experiment.tokens(case)
        proxy, proxy_receipt = fact_proxy(case)
        samplings = {}
        indexes = {}
        for policy in ('uniform', 'fact-mixed'):
            indexes[policy], samplings[policy] = production_module.cache_supervision_positions(
                policy, len(experiment.target_protocol.front), tokens['target_prefix'],
                case=proxy if policy == 'fact-mixed' else case,
                tokenizer=experiment.target_tokenizer, device=experiment.target.device)
            if samplings[policy]['sample_count'] != 128:
                raise ValueError('wrong cache sampling count')
        certified = next(r for r in preflight_rows if r['id'] == case['id'])
        if certified['token_stream_hash'] != digest_json(tokens) or certified['sampling'] != samplings:
            raise ValueError('GPU token stream/sampling differs from CPU preflight')
        source = experiment.source_capture(tokens)
        native = experiment.target.capture(tokens['target_prefix'])
        answer = experiment.target_tokenizer.encode(case.get('supervised_answer', case['answer']), add_special_tokens=False) + [experiment.answer_eos]
        with torch.no_grad():
            teacher = experiment.target.token_loss_logits(native, tokens['suffix'], answer)
        before = len(experiment.target.forward_lengths)
        mapped = experiment.translated(source, tokens)
        student = experiment.target.token_loss_logits(mapped, tokens['suffix'], answer)
        lengths = experiment.target.forward_lengths[before:]
        if lengths != [len(tokens['suffix']) + len(answer) - 1]:
            raise RuntimeError('mapped receiver performed unexpected forward')
        # Reuse production implementation for separate unweighted terms.
        kl, _ = production_module.supervised_objective(student, teacher, answer, kl_weight=1., ce_weight=0.)
        ce, _ = production_module.supervised_objective(student, teacher, answer, kl_weight=0., ce_weight=1.)
        combined_base, _ = production_module.supervised_objective(student, teacher, answer, kl_weight=1., ce_weight=.5)
        losses = {'kl': kl, 'ce': ce,
                  'cache_uniform': cache_objective(experiment, mapped, native, indexes['uniform']),
                  'cache_fact': cache_objective(experiment, mapped, native, indexes['fact-mixed'])}
        losses['combined_uniform'] = combined_base + .05 * losses['cache_uniform']
        losses['combined_fact'] = combined_base + .05 * losses['cache_fact']
        scalars = {name: float(loss.detach()) for name, loss in losses.items()}
        if not all(math.isfinite(value) for value in scalars.values()):
            raise FloatingPointError('nonfinite loss')
        gradients, clipped, clipping = gradients_and_clipping(losses, [p for _, p in params])
        row = dict(expected, losses=scalars, sampling=samplings, sampling_proxy=proxy_receipt,
                   token_stream_hash=digest_json(tokens), answer_ids=answer,
                   source_positions=tokens['source_positions'], target_positions=tokens['target_positions'],
                   suffix_positions=len(tokens['suffix']), mapped_forward_lengths=lengths,
                   receiver_context_prefill_in_mapped_arm=False,
                   raw_gradient_comparisons=summarize_gradients(params, gradients),
                   clipped_gradient_comparisons=summarize_gradients(params, clipped), clipping=clipping,
                   elapsed_seconds_including_cpu_attribution=time.monotonic() - started,
                   peak_cuda_allocated_bytes={str(i): torch.cuda.max_memory_allocated(i) for i in (0, 1)},
                   peak_cuda_reserved_bytes={str(i): torch.cuda.max_memory_reserved(i) for i in (0, 1)})
        if any(p.grad is not None for _, p in params):
            raise RuntimeError('unexpected mapper .grad population')
        if state_digest(experiment.mapper) != mapper_before or frozen_audit(experiment) != frozen_before:
            raise RuntimeError('model or mapper changed during diagnostic')
        with (output / 'rows.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        rows.append(row)
        del source, native, teacher, mapped, student, losses, kl, ce, combined_base, gradients, clipped
    manifest = dict(protocol=protocol, experiment_manifest=experiment.manifest,
                    mapper_before_sha256=mapper_before, mapper_after_sha256=state_digest(experiment.mapper),
                    frozen_before=frozen_before, frozen_after=frozen_audit(experiment),
                    rows=len(rows), parameter_names=[name for name, _ in params],
                    optimizer_created=False, optimizer_steps=0, backward_calls=0,
                    checkpoint_written=False, scientific_success=False, attribution=classify(rows))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest
