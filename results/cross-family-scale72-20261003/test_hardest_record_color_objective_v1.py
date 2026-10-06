from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import random
import re
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRODUCTION = REPO / 'research/router/research/real_kv_transfer'
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import hardest_record_color_objective_v1 as objective  # noqa: E402


def production_module(filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(filename.removesuffix('.py'), PRODUCTION / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def production_functions(filename: str, names: set[str], namespace: dict[str, Any]) -> Any:
    tree = ast.parse((PRODUCTION / filename).read_text())
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                               and node.name in names], type_ignores=[])
    exec(compile(selected, str(PRODUCTION / filename), 'exec'), namespace)
    return types.SimpleNamespace(**namespace)


def real_cpu_helpers() -> tuple[Any, Any]:
    packer = production_module('cross_family_training.py')
    data = production_functions('cross_family_scale_data.py', {'identity', 'token_hash', 'expand_questions'}, {
        'Any': Any, 'FACT': objective.FACT, 'hashlib': hashlib, 'json': json, 're': re,
        'enumerate_training_questions': packer.enumerate_training_questions,
    })
    scale72 = production_functions('cross_family_scale72.py', {
        '_refresh_length_case_metadata', '_counterfactual_training_case'}, {
        'Any': Any, 'identity': data.identity, 'token_hash': data.token_hash, 'expand_questions': data.expand_questions,
    })
    return scale72, packer


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2
    colors = {'red': 11, 'blue': 12, 'green': 13, 'orange': 14, 'purple': 15, 'white': 16}
    pattern = re.compile(r'red|blue|green|orange|purple|white')

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        ids = []
        end = 0
        for match in self.pattern.finditer(text):
            ids.extend(100 + ord(char) for char in text[end:match.start()])
            ids.append(self.colors[match.group()])
            end = match.end()
        ids.extend(100 + ord(char) for char in text[end:])
        return ids


def case(index: int = 0, *, colors: list[str] | None = None) -> dict[str, Any]:
    colors = colors or ['red', 'red', 'blue', 'green', 'green', 'orange', 'purple', 'white']
    wrong = [colors[2], colors[1], colors[0], *colors[3:]]
    names = [f'box{index}_{i}' for i in range(8)]
    gaps = ['<prefix>\n'] + [f'\n filler-slot-{i}\t' for i in range(7)] + ['\n<end>']
    def prefix(values):
        return gaps[0] + ''.join(f'The {name} box is {color}.' + gaps[i + 1]
                               for i, (name, color) in enumerate(zip(names, values, strict=True)))
    result = {'id': f'case{index}', 'base_id': f'base{index}', 'prefix': prefix(colors), 'wrong_prefix': prefix(wrong),
              'suffix': f'\nWhat color is the {names[0]} box?\nAnswer: ', 'answer': colors[0], 'wrong_answer': wrong[0]}
    scale72, _ = real_cpu_helpers()
    result.update(original_identity=scale72.identity(result['prefix']), wrong_identity=scale72.identity(result['wrong_prefix']))
    return result


@pytest.fixture
def cpu_modules(monkeypatch):
    scale72, packer = real_cpu_helpers()
    for name, module in {
        'router.research.real_kv_transfer.cross_family_training': packer,
        'router.research.real_kv_transfer.cross_family_scale_data': types.SimpleNamespace(expand_questions=scale72.expand_questions),
        'router.research.real_kv_transfer.cross_family_multigpu': types.SimpleNamespace(
            build_cache_from_content=lambda value, model, *, normalize_keys: value),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return scale72, packer


def test_determinism_exact_namespaced_rng_first_valid_draw_and_no_global_rng_change():
    original = case()
    identity = hashlib.sha256(json.dumps(sorted(objective.FACT.findall(original['prefix']))).encode('utf-8')).hexdigest()
    material = f'record-order-v1:202610052:{identity}'.encode('ascii')
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest(), 'big'))
    permutation, attempt = [], 0
    for attempt in range(1, 100001):
        permutation = list(range(8))
        rng.shuffle(permutation)
        if all(permutation[i] != i for i in range(8)) and not ({(i, i + 1) for i in range(7)} & set(zip(permutation, permutation[1:]))):
            break
    state = random.getstate()
    result, draws = objective.deterministic_permutation_record(identity)
    assert result == tuple(permutation) and draws == attempt
    assert random.getstate() == state
    for index in range(128):
        order = objective.deterministic_permutation(hashlib.sha256(str(index).encode()).hexdigest())
        assert objective.valid_permutation(order)
    assert objective.deterministic_permutation(identity) == result


def test_permutation_preserves_every_non_fact_byte_identity_and_qa(cpu_modules):
    scale72, _ = cpu_modules
    original = case()
    snapshot = copy.deepcopy(original)
    order = objective.deterministic_permutation(original['original_identity'])
    changed = objective.permute_case(original, order)
    assert original == snapshot
    for key in ('prefix', 'wrong_prefix'):
        facts = objective.FACT.findall(original[key])
        assert objective.FACT.findall(changed[key]) == [facts[i] for i in order]
        assert objective.non_fact_segments(original[key]) == objective.non_fact_segments(changed[key])
        assert scale72.identity(changed[key]) == scale72.identity(original[key])
    def qa(value):
        return {question['suffix']: (question['answer'], question['wrong_answer'])
                for question in scale72.expand_questions([value])}
    assert qa(original) == qa(changed)
    assert changed['suffix'] == original['suffix'] and changed['answer'] == original['answer']


@pytest.mark.parametrize('order', [list(range(8)), [1, 2, 3, 4, 5, 6, 7, 0], [7] * 8, [False, 2, 3, 4, 5, 6, 7, 1]])
def test_invalid_permutations_refused(order):
    with pytest.raises(ValueError, match='permutation'):
        objective.permute_case(case(), order)


def test_fixed_cap_exhaustion_has_no_fallback(monkeypatch):
    monkeypatch.setattr(objective, 'MAXIMUM_DRAWS', 3)
    monkeypatch.setattr(objective.random, 'Random', lambda seed: types.SimpleNamespace(shuffle=lambda candidate: None))
    with pytest.raises(RuntimeError, match='fixed draw bound'):
        objective.deterministic_permutation('a' * 64)


class Mapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.2))
        self.weight = torch.nn.Parameter(torch.tensor(3.0), requires_grad=False)
        self.register_buffer('y_scale', torch.tensor([2.0]))

    def forward(self, value):
        return value * self.theta


class Receiver(torch.nn.Module):
    coefficients: torch.Tensor
    def __init__(self):
        super().__init__()
        self.generation_config = types.SimpleNamespace(eos_token_id=2)
        coefficients = torch.zeros(32)
        coefficients[11:17] = torch.tensor([0.1, 0.3, -0.2, 0.4, -0.1, 0.2])
        self.register_buffer('coefficients', coefficients)
        self.calls = 0

    def forward(self, *, input_ids, past_key_values, logits_to_keep, **kwargs):
        self.calls += 1
        logits = past_key_values.mean() * self.coefficients.view(1, 1, -1)
        return types.SimpleNamespace(logits=logits.expand(1, logits_to_keep, -1).clone())


def runtime():
    return types.SimpleNamespace(mapper=Mapper(), source=torch.nn.Module(), target=Receiver(),
                                 target_tokenizer=Tokenizer(), mapper_device='cpu', target_input_device='cpu')


def test_four_context_equal_mean_gradient_one_clip_step_and_sequential_release(cpu_modules, monkeypatch):
    scale72, packer = cpu_modules
    model = runtime()
    contexts = [case(index, colors=colors) for index, colors in enumerate([
        ['red', 'red', 'red', 'red', 'red', 'red', 'red', 'blue'],
        ['red', 'blue', 'green', 'orange', 'purple', 'white', 'red', 'blue'],
        ['green', 'green', 'blue', 'blue', 'orange', 'orange', 'purple', 'purple'],
        ['white', 'purple', 'orange', 'green', 'blue', 'red', 'white', 'purple'],
    ])]
    # Independently build the mathematical mean and backward it once.
    theta = torch.tensor(0.2, requires_grad=True)
    ce_terms, mse_terms, hinges = [], [], []
    pair_counts = []
    for index, context in enumerate(contexts):
        scalar = theta * (index + 1)
        logits = scalar * model.target.coefficients.view(1, -1).expand(2, -1)
        questions = scale72.expand_questions([context])
        pairs, _ = objective.hardest_color_candidates(context, questions, Tokenizer(), 2)
        pair_counts.append(len(pairs))
        ce_terms.append(torch.stack([F.cross_entropy(logits, packer.pack_teacher_forcing(Tokenizer(), [q], 'cpu', 2)['labels'][0, -2:], reduction='sum') for q in questions]).sum() / 16)
        mse_terms.append(((scalar - index / 10) / 2).square())
        hinges.append(torch.stack([torch.relu(1 - (logits[0, gold] - logits[0, list(negative)].max())) for gold, negative in pairs.values()]).mean())
    loss = torch.stack([c + .05 * m + .1 * h for c, m, h in zip(ce_terms, mse_terms, hinges, strict=True)]).mean()
    loss.backward()
    assert theta.grad is not None
    expected_gradient = theta.grad.detach().clone()
    calls = {'capture': 0, 'clip': 0, 'step': 0, 'zero': 0}
    refs = []
    def capture(runtime, context):
        assert all(ref() is None for ref in refs), 'previous context features were retained'
        index = contexts.index(context)
        calls['capture'] += 1
        source = torch.full((1, 2, 1), float(index + 1))
        target = torch.full((1, 2, 1), float(index) / 10)
        refs.extend([weakref.ref(source), weakref.ref(target)])
        return {'source': source, 'target': target}
    optimizer = torch.optim.SGD([model.mapper.theta], lr=.01)
    def step():
        calls['step'] += 1
        assert model.mapper.theta.grad is not None
        torch.testing.assert_close(model.mapper.theta.grad, expected_gradient.clamp(-1, 1), rtol=1e-5, atol=1e-7)
    def zero_grad(**kwargs):
        calls['zero'] += 1
        model.mapper.zero_grad(**kwargs)
    real_clip = torch.nn.utils.clip_grad_norm_
    def clip(parameters, *args, **kwargs):
        calls['clip'] += 1
        return real_clip(parameters, *args, **kwargs)
    monkeypatch.setattr(optimizer, 'step', step)
    monkeypatch.setattr(optimizer, 'zero_grad', zero_grad)
    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', clip)
    metrics = objective.train_update(model, contexts, optimizer, capture_training_case=capture)
    assert calls == {'capture': 4, 'clip': 1, 'step': 1, 'zero': 1}
    assert model.target.calls == 32
    assert pair_counts == [8, 8, 8, 8]
    assert metrics['loss'] == pytest.approx(float(loss.detach()), abs=1e-6)
    assert metrics['ce'] == pytest.approx(float(torch.stack(ce_terms).mean().detach()), abs=1e-6)
    assert metrics['mse'] == pytest.approx(float(torch.stack(mse_terms).mean().detach()), abs=1e-6)
    assert metrics['hinge'] == pytest.approx(float(torch.stack(hinges).mean().detach()), abs=1e-6)
    assert metrics['eligible_questions'] == sum(pair_counts)
    assert metrics['total_negatives'] == 112 and metrics['min_negatives'] == 1 and metrics['max_negatives'] == 5
    assert metrics['target_forwards'] == 32
    assert metrics['contexts'] == 4 and metrics['questions'] == 32 and metrics['supervised_tokens'] == 64
    assert model.mapper.weight.grad is None


@pytest.mark.parametrize('failure', ['teacher_trainable', 'capture_grad', 'capture_nonfinite', 'three_contexts', 'frozen_mapper_grad'])
def test_training_refuses_invalid_capture_or_gradient_contract(cpu_modules, failure):
    model = runtime()
    contexts = [case(index) for index in range(4)]
    if failure == 'teacher_trainable':
        model.target.register_parameter('bad', torch.nn.Parameter(torch.tensor(1.0)))
    if failure == 'three_contexts':
        contexts.pop()
    def capture(runtime, context):
        if failure == 'frozen_mapper_grad':
            model.mapper.weight.grad = torch.ones_like(model.mapper.weight)
        return {'source': torch.full((1, 2, 1), float('nan') if failure == 'capture_nonfinite' else 1.0,
                                     requires_grad=failure == 'capture_grad'), 'target': torch.zeros(1, 2, 1)}
    optimizer = torch.optim.SGD([model.mapper.theta], lr=.01)
    before = model.mapper.theta.detach().clone()
    with pytest.raises((ValueError, AssertionError)):
        objective.train_update(model, contexts, optimizer, capture_training_case=capture)
    torch.testing.assert_close(model.mapper.theta.detach(), before)


def test_candidates_cover_all_eight_questions_deduplicate_and_exclude_gold(cpu_modules):
    scale72, _ = cpu_modules
    original = case()
    questions = scale72.expand_questions([original])
    pairs, audit = objective.hardest_color_candidates(original, questions, Tokenizer(), 2)
    assert set(pairs) == set(range(8))
    assert audit == {'eligible_count': 8, 'total_negatives': 40, 'min_negatives': 5, 'max_negatives': 5}
    for index, (gold, negatives) in pairs.items():
        assert gold == Tokenizer.colors[questions[index]['answer']]
        assert negatives == tuple(sorted(set(Tokenizer.colors.values()) - {gold}))
    # Both the first record and the repeated adjacent color are now eligible.
    assert pairs[0] == pairs[1]


def test_hinge_uses_highest_candidate_not_sum_neighbor_or_out_of_set_logit():
    logits = torch.tensor([0., 2., 3., 4., 100.], requires_grad=True)
    hinge, signed = objective.hardest_color_hinge(logits, 1, (0, 2, 3))
    assert float(hinge.detach()) == 3 and float(signed.detach()) == -2
    hinge.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([0., -1., 0., 1., 0.]))
    inactive, _ = objective.hardest_color_hinge(torch.tensor([0., 4., 1.]), 1, (0, 2))
    assert float(inactive) == 0


def test_hinge_tie_has_sorted_id_deterministic_subgradient():
    logits = torch.tensor([2., 1., 2.], requires_grad=True)
    hinge, _ = objective.hardest_color_hinge(logits, 1, (0, 2))
    hinge.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([1., -1., 0.]))


@pytest.mark.parametrize('negative', [(), (1,), (0, 0), (2, 0), (0, 99), (False, 2)])
def test_hinge_rejects_invalid_candidates(negative):
    with pytest.raises(ValueError, match='candidates'):
        objective.hardest_color_hinge(torch.zeros(4), 1, negative)


@pytest.mark.parametrize('failure', ['all_same', 'duplicate_name', 'question_order', 'collision', 'eos', 'boundary', 'inconsistent'])
def test_candidate_set_rejects_geometry_or_token_identity_ambiguity(cpu_modules, failure):
    scale72, _ = cpu_modules
    original = case(colors=['red'] * 8) if failure == 'all_same' else case()
    questions = scale72.expand_questions([original])
    tokenizer = Tokenizer()
    if failure == 'duplicate_name':
        original['prefix'] = original['prefix'].replace('box0_1', 'box0_0')
    if failure == 'question_order':
        questions[0], questions[1] = questions[1], questions[0]
    if failure in ('collision', 'eos'):
        tokenizer.colors = {**tokenizer.colors, 'white': 11 if failure == 'collision' else 2}
    if failure == 'boundary':
        class BrokenBoundary(Tokenizer):
            def encode(self, text, *, add_special_tokens):
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                if text == questions[0]['suffix'] + 'white':
                    ids[-1] = 99
                return ids
        tokenizer = BrokenBoundary()
    if failure == 'inconsistent':
        class Inconsistent(Tokenizer):
            state = False
            def encode(self, text, *, add_special_tokens):
                if 'What color' in text:
                    self.state = 'box0_1' in text
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                return [id_ + 20 if self.state and id_ == 11 else id_ for id_ in ids]
        tokenizer = Inconsistent()
    with pytest.raises(ValueError):
        objective.hardest_color_candidates(original, questions, tokenizer, 2)


@pytest.mark.parametrize('field', ['input_ids', 'attention_mask', 'labels'])
def test_every_candidate_requires_full_packer_geometry(cpu_modules, monkeypatch, field):
    scale72, packer = cpu_modules
    original = case()
    real = packer.pack_teacher_forcing
    def corrupt(tokenizer, questions, device, eos):
        batch = real(tokenizer, questions, device, eos)
        # Corrupt a nongold candidate that is not this question's predecessor.
        if questions[0]['answer'] == 'white':
            batch[field] = batch[field].clone()
            batch[field][0, -1] += 1
        return batch
    monkeypatch.setattr(packer, 'pack_teacher_forcing', corrupt)
    with pytest.raises(ValueError, match='production packer'):
        objective.hardest_color_candidates(original, scale72.expand_questions([original]), Tokenizer(), 2)
