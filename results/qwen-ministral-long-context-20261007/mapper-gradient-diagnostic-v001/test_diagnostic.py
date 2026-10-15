import ast
import copy
import json
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
import diagnostic as d


def test_pair_math_and_blocking():
    a = [torch.tensor([3., 4.]), torch.zeros(70000)]
    b = [torch.tensor([0., 5.]), torch.zeros(70000)]
    stats = d.pair_stats(a, b)
    assert stats['left_norm'] == stats['right_norm'] == 5
    assert stats['dot'] == 20
    assert stats['cosine'] == .8
    assert stats['relative_change'] == pytest.approx(math.sqrt(10) / 5)


def test_zero_is_explicit_not_cosine_one():
    stats = d.pair_stats([torch.zeros(3)], [torch.ones(3)])
    assert stats['cosine'] is None and stats['relative_change'] is None
    assert stats['zero_vector']


def test_nonfinite_rejected():
    with pytest.raises(FloatingPointError):
        d.pair_stats([torch.tensor([float('nan')])], [torch.ones(1)])


def test_shape_rejected():
    with pytest.raises(ValueError):
        d.pair_stats([torch.ones(2)], [torch.ones(3)])


def test_gradients_match_actual_objective_and_original_clip():
    p = torch.nn.Parameter(torch.tensor([3., 4.]))
    before = p.detach().clone()
    losses = {name: ((i + 1) * p.square()).sum() for i, name in enumerate(d.TERMS)}
    raw, clipped, receipts = d.gradients_and_clipping(losses, [p])
    assert p.grad is None and torch.equal(before, p)
    for i, name in enumerate(d.TERMS):
        assert torch.equal(raw[name][0], 2 * (i + 1) * before)
    for name in ('combined_uniform', 'combined_fact'):
        q = torch.nn.Parameter(before.clone())
        q.grad = raw[name][0].clone()
        expected_norm = torch.nn.utils.clip_grad_norm_([q], 1.)
        assert torch.equal(clipped[name][0], q.grad)
        assert receipts[name]['original_device_norm'] == float(expected_norm)


def test_clipping_below_threshold_does_not_change_gradient():
    p = torch.nn.Parameter(torch.tensor([.001]))
    raw, clipped, _ = d.gradients_and_clipping({name: p.square().sum() for name in d.TERMS}, [p])
    assert torch.equal(raw['combined_uniform'][0], clipped['combined_uniform'][0])


def test_state_digest_includes_buffers_and_does_not_change_state():
    model = torch.nn.Linear(2, 2)
    model.register_buffer('example', torch.ones(1))
    first = d.state_digest(model)
    assert first == d.state_digest(model)
    model.example.add_(1)
    assert first != d.state_digest(model)


def test_proxy_is_only_sampling_split_change():
    original = {'id': 'dev-test', 'split': 'dev', 'fact_positions': [1], 'prefix': 'abc'}
    proxy, receipt = d.fact_proxy(original)
    assert original['split'] == 'dev' and proxy['split'] == 'train'
    assert receipt['original_case_hash'] == d.digest_json(original)
    assert receipt['sampling_proxy_hash'] == d.digest_json(proxy)
    assert set(receipt['changed_fields']) == {'split'}


@pytest.mark.parametrize('split', ['train', 'final', None])
def test_proxy_rejects_other_namespaces(split):
    with pytest.raises(ValueError):
        d.fact_proxy({'split': split})


def test_protocol_fixed_identity():
    protocol = json.loads((Path(__file__).parent / 'protocol.json').read_text())
    d.validate_protocol(protocol)
    assert len({x['case_hash'] for x in protocol['cases']}) == 12
    for key, replacement in [('seed', 1), ('chunk_size', 2048), ('mode', 'residual'),
                             ('objective_weights', {'kl': 1, 'ce': .5, 'cache': .1}),
                             ('checkpoint_sha256', 'wrong'), ('cases', protocol['cases'][:-1])]:
        other = copy.deepcopy(protocol)
        other[key] = replacement
        with pytest.raises(ValueError):
            d.validate_protocol(other)


def test_no_backward_optimizer_checkpoint_writes():
    tree = ast.parse(Path(d.__file__).read_text())
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    attrs = [node.attr for node in calls if isinstance(node, ast.Attribute)]
    assert not set(attrs) & {'backward', 'step', 'save', 'save_checkpoint'}
    assert 'optim' not in [node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
    assert not any(isinstance(node, ast.Attribute) and node.attr == 'grad' and isinstance(node.ctx, ast.Store)
                   for node in ast.walk(tree))


def test_parameter_group_comparisons():
    p = torch.nn.Parameter(torch.zeros(2))
    stats = d.summarize_gradients([('maps.k.0.linear.weight', p), ('maps.v.0.up.weight', p)],
                                 {'a': [torch.ones(2), torch.ones(2)], 'b': [torch.ones(2), -torch.ones(2)]})
    assert stats['whole_mapper']['a__b']['cosine'] == 0
    assert stats['side:k']['a__b']['cosine'] == pytest.approx(1)
    assert stats['side:v']['a__b']['cosine'] == pytest.approx(-1)


def test_preregistered_classification_requires_every_cell_and_retains_prose():
    protocol = json.loads((Path(__file__).parent / 'protocol.json').read_text())
    rows = []
    for case in protocol['cases']:
        rows.append(dict(case, **{f'{phase}_gradient_comparisons': {'whole_mapper': {
            'combined_uniform__combined_fact': {'relative_change': .05, 'cosine': .999}}}
            for phase in ('raw', 'clipped')}))
    assert d.classify(rows)['small_perturbation']
    rows[0]['raw_gradient_comparisons']['whole_mapper']['combined_uniform__combined_fact']['relative_change'] = .051
    assert not d.classify(rows)['small_perturbation']
    with pytest.raises(ValueError):
        d.classify(rows[:-1])


def test_cache_objective_exact_normalization_and_fact_duplicate_weighting():
    from types import SimpleNamespace
    mapped = {'k': [torch.tensor([[0.], [2.], [4.]], requires_grad=True)],
              'v': [torch.tensor([[0.], [4.], [8.]], requires_grad=True)]}
    native = {k: [torch.zeros(3, 1)] for k in mapped}
    exp = SimpleNamespace(target=SimpleNamespace(device='cpu', layers=[0]),
                          mapper=SimpleNamespace(maps={k: [SimpleNamespace(y_scale=torch.tensor([2.]))] for k in mapped}))
    assert float(d.cache_objective(exp, mapped, native, torch.tensor([1, 2])).detach()) == 6.25
    assert float(d.cache_objective(exp, mapped, native, torch.tensor([1, 1, 2])).detach()) == 5.0


def test_production_parameter_names_accepted():
    assert d.group_name('maps.k.7.linear.bias') == ('maps.k.7', 'linear.bias', 'k')
    assert d.group_name('maps.v.0.down.weight') == ('maps.v.0', 'down.weight', 'v')


def test_worker_fixed_args_and_local_only_paths():
    import worker
    class FakeProduction:
        @staticmethod
        def parse_args(args):
            return args
    args = worker.make_args(FakeProduction(), {'root': '/root', 'checkpoint': '/fixed.pt'}, '/fresh')
    assert args[:1] == ['evaluate']
    for flag, value in [('--seed', '20261016'), ('--mode', 'joint'), ('--rank', '64'), ('--chunk-size', '512')]:
        assert args[args.index(flag) + 1] == value
    tree = ast.parse(Path(worker.__file__).read_text())
    attrs = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
    assert not set(attrs) & {'Popen', 'system', 'spawn', 'save_checkpoint', 'train', 'fit_captures'}


def test_checked_json_rejects_unbound_file(tmp_path):
    import worker
    p = tmp_path / 'binding.json'
    p.write_text('{}')
    assert worker.checked_json(p, d.sha_file(p)) == {}
    with pytest.raises(ValueError):
        worker.checked_json(p, '0' * 64)
