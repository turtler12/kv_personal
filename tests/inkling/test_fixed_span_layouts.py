import pytest
import torch

from kvt_vllm.inkling_periodic_aux import layout_positions, positions
from scripts.inkling_fixed_span_development import span_groups


@pytest.mark.parametrize("n", [13, 69, 70, 75, 76, 1000, 1036, 1100, 16385])
@pytest.mark.parametrize("layout", ["bookends8", "span128"])
def test_fixed_layouts_hold_native_cost_and_cover_original_in_order(n, layout):
    head = 12
    pos = layout_positions(n, head, layout)
    assert len(pos) == len(positions(n, head))
    assert pos == sorted(set(pos)) and pos[:head] == list(range(head))
    assert max(pos) < n
    if len(pos) > head:
        grouped = span_groups(n, head, torch.tensor(pos), layout)
        assert grouped.shape == (n,)
        assert grouped[:head].tolist() == list(range(head))
        assert sorted(set(grouped.tolist())) == list(range(len(pos)))


def test_bookends_and_spans_keep_contiguous_native_text():
    n = 2060
    h = 12
    assert layout_positions(n, h, "bookends8") == list(range(140)) + list(range(1932, 2060))
    assert layout_positions(n, h, "span128") == list(range(12)) + list(range(908, 1036)) + list(range(1932, 2060))
    with pytest.raises(ValueError):
        layout_positions(n, h, "semantic")
