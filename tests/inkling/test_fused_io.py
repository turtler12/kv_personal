"""Reject incorrect state ownership before any fused native-page write."""

import pytest

from kvt_vllm.inkling_fused_io import descriptors
from scripts.inkling_fused_io_gate import arena_for, fixture


def setup():
    bridge, tables = fixture(9, True)
    return bridge, tables, arena_for(bridge, 9, device='cpu')


def test_grouped_descriptors_cover_every_retained_state_once():
    bridge, tables, arena = setup()
    packed, groups, _ = descriptors(bridge, tables, arena, 'target')
    assert {key: len(rows) for key, rows in groups.items()} == {'global': 2, 'local': 10, 'conv': 24}
    assert sum(row[3] for rows in groups.values() for row in rows) == packed.numel()
    assert groups['global'][0][4] == 0
    assert groups['local'][0][4] == 5
    assert groups['conv'][0][4] == 6


@pytest.mark.parametrize('bad', [0, 1000])
def test_unallocated_or_out_of_range_physical_pages_are_rejected(bad):
    bridge, tables, arena = setup()
    tables['a5'][0] = bad
    with pytest.raises(ValueError, match='unallocated'):
        descriptors(bridge, tables, arena, 'target')


def test_aliasing_physical_pages_are_rejected():
    bridge, tables, arena = setup()
    tables['a5'][0] = tables['a5'][1]
    with pytest.raises(ValueError, match='alias'):
        descriptors(bridge, tables, arena, 'target')


def test_wrong_slot_shape_and_missing_extent_are_rejected():
    bridge, tables, arena = setup()
    arena.slots['target/0/1/cached_k']['shape'][0] += 1
    with pytest.raises(ValueError, match='shape'):
        descriptors(bridge, tables, arena, 'target')
    bridge, tables, arena = setup()
    arena.slots['target/0/0/cached_k']['offset'] += 2
    with pytest.raises(ValueError, match='noncontiguous'):
        descriptors(bridge, tables, arena, 'target')
