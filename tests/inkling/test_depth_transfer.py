"""Donor depth contracts, full-model controls, and truncation invariants."""

from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_fixed_tail_device import early_neighbors
from scripts.inkling_ridge_capture import source_visits


def layouts():
    return [dict(type='global' if i % 6 == 5 else 'local') for i in range(48)]


@pytest.mark.parametrize('cut', [6, 12, 24, 48])
def test_neighbors_never_require_unexecuted_visits(cut):
    layout = layouts()
    for target in range(48):
        found = depth.neighbors(layout, layout, target, cut)
        assert len(found) == 2 and all(i < cut for i in found)
        assert all(layout[i]['type'] == layout[target]['type'] for i in found)
    assert depth.neighbors(layout, layout, 47, 6) == [5, 5]
    assert depth.neighbors(layout, layout, 47, 12) == [11, 5]
    assert depth.neighbors(layout, layout, 46, 6) == [4, 3]


def test_existing_24_and_48_checkpoint_neighbor_order_is_unchanged():
    layout = layouts()
    for visit in range(48):
        assert depth.neighbors(layout, layout, visit, 24) == early_neighbors(layout, layout, visit)
        assert depth.neighbors(layout, layout, visit, 48) == source_visits(layout, layout, visit)


@pytest.mark.parametrize('cut', [6, 12, 24, 48])
def test_trace_checks_every_rank_and_input_position(cut):
    trace = [[dict(tokens=8192, visits=cut), dict(tokens=64, visits=cut)] for _ in range(8)]
    depth.validate_steps(trace, 8, 8256, cut)
    trace[7][1]['visits'] = cut + 1
    with pytest.raises(ValueError, match='declared visits'):
        depth.validate_steps(trace, 8, 8256, cut)


def test_native_control_restores_all_48_visits(monkeypatch):
    calls = []
    service = object.__new__(depth.Service)
    service.role = 'mini'
    service.info = {'identity': {'world': 2}}

    def rpc(name, args=()):
        calls.append((name, args))
        if name == 'inkling_depth_steps':
            return [[dict(tokens=3, visits=48)] for _ in range(2)]

    service.llm = SimpleNamespace(collective_rpc=rpc)
    monkeypatch.setattr(depth.fast.Service, 'request', lambda self, route, body, emit: {'token_ids': [1]})
    result = service.request('/native-mini', {'input_ids': [1, 2, 3]}, None)
    assert calls[0] == ('inkling_depth_mode', (48,))
    assert result['donor_step_trace'][0][0]['visits'] == 48


def test_untrained_proxy_is_rejected_before_mapping():
    ridge = SimpleNamespace(index={'run': {}, 'source_visit_limit': 24})
    arena = SimpleNamespace(config={'source_visit_limit': 6})
    with pytest.raises(ValueError, match='proxies are rejected'):
        depth.DepthMapper(ridge, arena)
