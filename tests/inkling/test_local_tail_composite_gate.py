import pytest
import torch

from scripts.inkling_local_tail_composite_gate import compare_overlays


class Arena:
    def __init__(self):
        self.values = {'a': torch.tensor([1., 2.]), 'b': torch.tensor([3.])}

    def tensor(self, key):
        return self.values[key]


def test_both_overlays_receive_identical_base_without_republishing():
    arena = Arena()
    starts = []

    def run():
        starts.append(arena.tensor('a').clone())
        arena.tensor('a').add_(5)
        return {'complete': True}

    assert compare_overlays(arena, list(arena.values), run, run) == {'complete': True}
    assert all(torch.equal(x, torch.tensor([1., 2.])) for x in starts)
    assert torch.equal(arena.tensor('a'), torch.tensor([6., 7.]))


def test_failed_optimized_write_cannot_inherit_reference_values():
    arena = Arena()
    with pytest.raises(Exception, match='optimized bounded target differs'):
        compare_overlays(arena, list(arena.values), lambda: arena.tensor('a').add_(5), lambda: {})
