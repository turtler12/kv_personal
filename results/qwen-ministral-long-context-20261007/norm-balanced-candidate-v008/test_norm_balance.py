"""Local CPU mathematical, mutation, integration, and fail-closed checks."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

import test_fact_supervision

candidate = test_fact_supervision.candidate

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location('tested_norm_balance', HERE / 'norm_balance.py')
nb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nb)
CASE = dict(split='train', task='composition')


def setup_model():
    mapper = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        mapper.weight.copy_(torch.tensor([[2., -3.]]))
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=3e-6, weight_decay=0.)
    return mapper, optimizer


@pytest.mark.parametrize('cache_scale,expected,lower,upper', [
    (1., .1, False, False), (100., .05, True, False), (1e-6, 5000., False, True)])
def test_actual_vjps_formula_bounds_and_detachment(cache_scale, expected, lower, upper):
    mapper, optimizer = setup_model()
    behavior = mapper.weight.square().sum()
    cache = cache_scale * behavior
    coefficient, record = nb.balanced_weight(behavior, cache, mapper=mapper,
                                            optimizer=optimizer, case=CASE)
    assert type(coefficient) is float
    assert coefficient == pytest.approx(expected)
    assert record['behavior_norm'] == pytest.approx(2 * 13 ** .5)
    assert record['cache_norm'] == pytest.approx(cache_scale * 2 * 13 ** .5)
    assert record['nominal_achieved_ratio'] == pytest.approx(expected * cache_scale)
    assert (record['lower_bound_hit'], record['upper_bound_hit']) == (lower, upper)
    assert record['probe_state_before'] == record['probe_state_after']
    assert mapper.weight.grad is None
    (behavior + coefficient * cache).backward()
    assert torch.allclose(mapper.weight.grad, 2 * mapper.weight * (1 + expected * cache_scale))


def test_real_final_backward_matches_direct_detached_objective_and_adamw(monkeypatch):
    mapper, optimizer = setup_model()
    reference = copy.deepcopy(mapper)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=3e-6, weight_decay=0.)
    original_grad = torch.autograd.grad
    references = []

    def tracked(*args, **kwargs):
        # The first set must already be released before the second is made.
        assert all(ref() is None for ref in references)
        result = original_grad(*args, **kwargs)
        references.extend(weakref.ref(g) for g in result if g is not None)
        return result

    monkeypatch.setattr(torch.autograd, 'grad', tracked)
    behavior = (mapper.weight * torch.tensor([[3., 4.]])).sum()
    cache = mapper.weight.square().sum()
    coefficient, _ = nb.balanced_weight(behavior, cache, mapper=mapper,
                                       optimizer=optimizer, case=CASE)
    assert all(ref() is None for ref in references)
    assert mapper.weight.grad is None
    (behavior + coefficient * cache).backward()
    direct = (reference.weight * torch.tensor([[3., 4.]])).sum() + coefficient * reference.weight.square().sum()
    direct.backward()
    assert torch.equal(mapper.weight.grad, reference.weight.grad)
    torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
    optimizer.step()
    reference_optimizer.step()
    assert torch.equal(mapper.weight, reference.weight)


def test_existing_grads_and_initialized_optimizer_state_are_preserved():
    mapper, optimizer = setup_model()
    mapper.weight.square().sum().backward()
    optimizer.step()
    before = nb.probe_state(mapper, optimizer)
    grad_object = mapper.weight.grad
    behavior = mapper.weight.square().sum()
    nb.balanced_weight(behavior, behavior * 2, mapper=mapper, optimizer=optimizer, case=CASE)
    assert mapper.weight.grad is grad_object
    assert nb.probe_state(mapper, optimizer) == before


@pytest.mark.parametrize('which', ['parameter', 'buffer', 'gradient', 'optimizer', 'trainability', 'mode'])
def test_probe_mutation_detected(monkeypatch, which):
    mapper, optimizer = setup_model()
    mapper.register_buffer('sentinel', torch.ones(1))
    original = torch.autograd.grad
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        with torch.no_grad():
            if which == 'parameter':
                mapper.weight.add_(1)
            elif which == 'buffer':
                mapper.sentinel.add_(1)
            elif which == 'gradient':
                mapper.weight.grad = torch.ones_like(mapper.weight)
            elif which == 'optimizer':
                optimizer.param_groups[0]['lr'] = 1.
            elif which == 'trainability':
                mapper.weight.requires_grad_(False)
            else:
                mapper.eval()
        return result
    monkeypatch.setattr(torch.autograd, 'grad', mutate)
    behavior = mapper.weight.sum()
    with pytest.raises(RuntimeError, match='probe mutated'):
        nb.balanced_weight(behavior, behavior * 2, mapper=mapper, optimizer=optimizer, case=CASE)


@pytest.mark.parametrize('kind', ['zero', 'nan', 'inf', 'detached', 'unrelated', 'vector'])
@pytest.mark.parametrize('term', ['behavior', 'cache'])
def test_invalid_objective_or_norm_fails_without_populating_grads(kind, term):
    mapper, optimizer = setup_model()
    good = mapper.weight.square().sum()
    bad = {'zero': good * 0, 'nan': good * float('nan'), 'inf': good * float('inf'),
           'detached': good.detach(), 'unrelated': torch.ones((), requires_grad=True),
           'vector': mapper.weight}[kind]
    args = (bad, good) if term == 'behavior' else (good, bad)
    with pytest.raises((FloatingPointError, RuntimeError)):
        nb.balanced_weight(*args, mapper=mapper, optimizer=optimizer, case=CASE)
    assert mapper.weight.grad is None


def test_finite_objective_with_infinite_derivative_fails():
    mapper, optimizer = setup_model()
    bad = (mapper.weight[0, 0] - 2).sqrt()
    assert torch.isfinite(bad)
    with pytest.raises(FloatingPointError, match='nonfinite probe norm'):
        nb.balanced_weight(bad, mapper.weight.square().sum(), mapper=mapper,
                           optimizer=optimizer, case=CASE)


def test_unused_parameters_require_explicit_names_and_are_zero_contributions():
    mapper, _ = setup_model()
    mapper.register_parameter('unused', torch.nn.Parameter(torch.ones(2)))
    optimizer = torch.optim.AdamW(mapper.parameters())
    behavior = mapper.weight.square().sum()
    with pytest.raises(RuntimeError, match='unexpected unused.*unused'):
        nb.balanced_weight(behavior, behavior * 2, mapper=mapper, optimizer=optimizer, case=CASE)
    coefficient, record = nb.balanced_weight(behavior, behavior * 2, mapper=mapper,
        optimizer=optimizer, case=CASE, allowed_unused=('unused',))
    assert coefficient == pytest.approx(.05)
    assert record['behavior_missing_parameters'] == record['cache_missing_parameters'] == ['unused']
    with pytest.raises(ValueError, match='unknown'):
        nb.balanced_weight(behavior, behavior * 2, mapper=mapper, optimizer=optimizer,
                           case=CASE, allowed_unused=('typo',))


@pytest.mark.parametrize('case', [dict(split='dev', task='lookup'),
    dict(split='final', task='lookup'), dict(split='train', task='natural'), {}])
def test_non_train_or_natural_case_rejected(case):
    mapper, optimizer = setup_model()
    behavior = mapper.weight.sum()
    with pytest.raises(ValueError, match='synthetic TRAIN'):
        nb.balanced_weight(behavior, behavior, mapper=mapper, optimizer=optimizer, case=case)


def test_optimizer_parameter_order_and_membership_are_guarded():
    mapper = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(list(mapper.parameters())[::-1])
    loss = mapper(torch.ones(2)).sum()
    with pytest.raises(ValueError, match='ordered trainable'):
        nb.balanced_weight(loss, loss, mapper=mapper, optimizer=optimizer, case=CASE)


def test_frozen_lm_audit_checks_both_requires_grad_and_grad_fields():
    model = torch.nn.Linear(2, 1)
    with pytest.raises(RuntimeError, match='frozen'):
        nb.frozen_audit({'lm': model})
    model.requires_grad_(False)
    assert nb.frozen_audit({'lm': model})['lm']['populated_gradients'] == 0
    model.weight.grad = torch.ones_like(model.weight)
    with pytest.raises(RuntimeError, match='frozen'):
        nb.frozen_audit({'lm': model})


def fixed_args():
    return ['train', '--root', 'root', '--output', 'out', '--checkpoint', 'init.pt',
            '--cache-loss-policy', 'norm-balanced', '--cache-supervision-policy', 'fact-mixed',
            '--mode', 'joint', '--rank', '64', '--seed', '20261016', '--chunk-size', '512',
            '--calibration-cases', '188', '--steps', '128', '--learning-rate', '3e-6',
            '--evaluate-every', '32', '--training-budgets', '16384', '32768',
            '--training-index-policy', 'per-budget']


def test_fixed_cli_and_throwaway_preflight(candidate):
    args = candidate.parse_args(fixed_args() + ['--norm-balance-preflight'])
    assert args.norm_balance_preflight and args.steps == 128
    experiment = candidate.Experiment.__new__(candidate.Experiment)
    experiment.args = args
    experiment.case = lambda split, index, budget: dict(split=split, index=index, budget=budget)
    schedule = [experiment.training_case_for_step(step)[0] for step in range(128)]
    for budget in (16384, 32768):
        assert [c['index'] for c in schedule if c['budget'] == budget] == list(range(188, 252))


@pytest.mark.parametrize('extra', [['--steps', '1'], ['--learning-rate', '1e-5'],
    ['--seed', '1'], ['--mode', 'affine'], ['--cache-supervision-policy', 'uniform'],
    ['--natural-bundle', 'natural'], ['--training-index-policy', 'sequential'],
    ['--chunk-size', '2048'], ['--evaluate-every', '16'], ['--rank', '32'],
    ['--calibration-cases', '187'], ['--dev-cases', '24'], ['--split', 'final']])
def test_v008_config_cannot_be_silently_tuned(candidate, extra):
    with pytest.raises(SystemExit):
        candidate.parse_args(fixed_args() + extra)


def test_preflight_requires_balancing_and_balancing_rejects_evaluation(candidate):
    with pytest.raises(SystemExit):
        candidate.parse_args(['train', '--root', 'r', '--output', 'o', '--norm-balance-preflight'])
    args = fixed_args()
    args[0] = 'evaluate'
    with pytest.raises(SystemExit):
        candidate.parse_args(args)


def test_checkpoint_rejection_precedes_training_or_dev(candidate, tmp_path):
    path = tmp_path / 'wrong.pt'
    path.write_bytes(b'wrong checkpoint')
    experiment = candidate.Experiment.__new__(candidate.Experiment)
    experiment.args = candidate.parse_args(fixed_args() + ['--checkpoint', str(path)])
    with pytest.raises(ValueError, match='preregistered initialization'):
        experiment.train()


def test_failed_preflight_keeps_failure_and_resource_record(candidate, monkeypatch, tmp_path):
    class FailedExperiment:
        def __init__(self, args):
            self.out = tmp_path
            self._preflight_started = candidate.time.perf_counter()
        def train(self):
            raise RuntimeError('preserve this failed attempt')
        def status(self, stage, **fields):
            candidate.atomic_json(self.out / 'status.json', dict(stage=stage, **fields))
    monkeypatch.setattr(candidate, 'Experiment', FailedExperiment)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 0)
    with pytest.raises(RuntimeError, match='preserve this failed attempt'):
        candidate.main(fixed_args() + ['--norm-balance-preflight'])
    report = json.loads((tmp_path / 'preflight-failure.json').read_text())
    assert not report['passed'] and not report['promotable'] and not report['checkpoint_saved']
    assert report['elapsed_seconds_unsynchronized'] >= 0
    assert 'preserve this failed attempt' in report['error']
    assert json.loads((tmp_path / 'status.json').read_text())['stage'] == 'failed'


def test_unchanged_inference_and_normalized_cache_objective():
    base = ast.parse((HERE.parent / 'fact-supervision-candidate-v007' / 'experiment.py').read_text())
    current = ast.parse((HERE / 'experiment.py').read_text())
    def methods(tree):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Experiment')
        return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    old, new = methods(base), methods(current)
    for name in old.keys() - {'train'}:
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    def cache_assignments(node):
        return [ast.dump(n) for n in ast.walk(node) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'cache_loss' for t in n.targets)]
    assert cache_assignments(old['train']) == cache_assignments(new['train'])


def test_real_checkpointed_mapper_backward_and_frozen_receiver(candidate):
    torch.manual_seed(7)
    mapper = candidate.CacheMapper(2, 2, 2, 2, rank=2)
    mapper.training_policy('joint')
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=3e-6, weight_decay=0.)
    receiver = torch.nn.Linear(8, 3).requires_grad_(False)
    source = {kind: [torch.randn(6, 2) for _ in range(2)] for kind in ('k', 'v')}
    mapped = mapper.translate(source, list(range(6)), chunk_size=2, output_device='cpu')
    joined = torch.cat([x.float() for kind in ('k', 'v') for x in mapped[kind]], dim=1)
    student = receiver(joined)
    behavior, _ = candidate.supervised_objective(student, torch.randn_like(student), [0, 1, 2, 0, 1, 2])
    cache = sum(x.float().square().mean() for kind in ('k', 'v') for x in mapped[kind]) / 4
    coefficient, record = nb.balanced_weight(behavior, cache, mapper=mapper, optimizer=optimizer, case=CASE)
    assert not record['behavior_missing_parameters'] and not record['cache_missing_parameters']
    assert all(p.grad is None for p in mapper.parameters())
    (behavior + coefficient * cache).backward()
    norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
    assert torch.isfinite(norm) and norm > 0
    assert all(p.grad is not None for p in mapper.parameters())
    optimizer.step()
    nb.frozen_audit({'receiver': receiver})


@pytest.mark.parametrize('preflight', [False, True])
def test_actual_train_control_flow_fixed_endpoint_and_throwaway_preflight(candidate, monkeypatch, tmp_path, preflight):
    checkpoint = tmp_path / 'initial.pt'
    checkpoint.write_bytes(b'toy fixture; no campaign checkpoint accessed')
    args = fixed_args() + ['--checkpoint', str(checkpoint)]
    if preflight:
        args.append('--norm-balance-preflight')
    experiment = candidate.Experiment.__new__(candidate.Experiment)
    experiment.args = candidate.parse_args(args)
    experiment.out = tmp_path
    experiment.mapper, _ = setup_model()
    # Keep train()'s original normalized-cache loop intact while redirecting only
    # the fixture's CUDA destination to CPU. Real hardware remains untested here.
    scale = SimpleNamespace(to=lambda _device: torch.ones(2))
    experiment.mapper.maps = {kind: [SimpleNamespace(y_scale=scale)] for kind in ('k', 'v')}
    frozen_source = torch.nn.Linear(1, 1).requires_grad_(False)
    frozen_receiver = torch.nn.Linear(4, 3, dtype=torch.float64).requires_grad_(False)
    raw = {kind: [torch.ones(3, 2, dtype=torch.float64)] for kind in ('k', 'v')}
    experiment.source = SimpleNamespace(wrapper=frozen_source)
    experiment.target = SimpleNamespace(
        wrapper=frozen_receiver, layers=[None], capture=lambda _: raw,
        token_loss_logits=lambda cache, suffix, answer: frozen_receiver(
            torch.cat([cache['k'][0], cache['v'][0]], dim=1))[:len(answer)])
    experiment.target_protocol = SimpleNamespace(front=[])
    experiment.target_tokenizer = SimpleNamespace(encode=lambda *a, **k: [0])
    experiment.answer_eos = 1
    experiment.case = lambda split, index, budget: dict(
        split=split, task='composition', id=f'{split}:{index}:{budget}', answer='x')
    experiment.tokens = lambda _: dict(target_prefix=[1, 2, 3], suffix=[1])
    experiment.source_capture = lambda _: raw
    experiment.translated = lambda source, tokens: {
        kind: [experiment.mapper.weight * value for value in source[kind]] for kind in ('k', 'v')}
    loaded, saved, evaluated = [], [], []
    experiment.load_checkpoint = lambda: loaded.append(True)
    experiment.save_checkpoint = lambda name, **kw: saved.append(name)
    experiment.status = lambda *a, **kw: None
    def evaluate(*args):
        evaluated.append(args[-1])
        return {str(budget): {'mapped': {'accuracy': .5}} for budget in (2048, 16384, 32768)}
    experiment.evaluate = evaluate
    monkeypatch.setattr(candidate, 'hashlib', SimpleNamespace(sha256=lambda _: SimpleNamespace(
        hexdigest=lambda: '767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a')))
    monkeypatch.setattr(candidate, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 0)
    original_zeros = torch.zeros
    def cpu_zeros(*args, **kwargs):
        if kwargs.get('device') == 'cuda:1':
            kwargs['device'] = 'cpu'
        return original_zeros(*args, **kwargs)
    monkeypatch.setattr(torch, 'zeros', cpu_zeros)
    monkeypatch.setattr(candidate, 'cache_supervision_positions', lambda *a, **kw: (
        torch.arange(128) % 3, {'policy': 'fact-mixed', 'positions': (torch.arange(128) % 3).tolist()}))
    initial = experiment.mapper.weight.detach().clone()
    experiment.train()
    assert loaded == [True]
    assert not torch.equal(experiment.mapper.weight, initial)
    rows = [json.loads(line) for line in (tmp_path / 'training.jsonl').read_text().splitlines()]
    assert len(rows) == (1 if preflight else 128)
    assert len((tmp_path / 'norm-balance-probes.jsonl').read_text().splitlines()) == len(rows)
    for row in rows:
        record = row['norm_balance']
        assert record['probe_state_unchanged']
        assert row['loss'] == pytest.approx(row['behavior_loss'] + record['applied_lambda'] * row['cache_loss'])
        assert record['nominal_achieved_ratio'] == pytest.approx(
            record['applied_lambda'] * record['cache_norm'] / record['behavior_norm'])
    if preflight:
        assert saved == evaluated == []
        assert not (tmp_path / 'selection.json').exists()
        report = json.loads((tmp_path / 'preflight.json').read_text())
        assert report['passed'] and report['train_cases'] == 1 and report['dev_cases'] == 0
        assert report['training_schedule_step_index'] == rows[0]['training_schedule_step_index'] == 1
        assert report['executed_optimizer_updates'] == 1
        assert rows[0]['case_id'] == 'train:188:32768' and rows[0]['budget'] == 32768
        assert rows[0]['step'] == 2
        assert not report['promotable'] and not report['checkpoint_saved']
    else:
        assert saved == [f'step-{step:05d}.pt' for step in (0, 32, 64, 96, 128)]
        assert evaluated == [f'dev-step-{step:05d}' for step in (0, 32, 64, 96, 128)]
        selection = json.loads((tmp_path / 'selection.json').read_text())
        assert selection['checkpoint'] == 'step-00128.pt'
        assert not selection['dev_outcomes_used_for_selection']
