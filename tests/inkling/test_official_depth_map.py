"""Full-capture evaluation must use exactly the fitted early donor feature coordinates."""

import pytest

from kvt_vllm.inkling_map import fitted_source_visits
from scripts.inkling_ridge_capture import source_visits


def layout():
    return [{"type": "full_attention" if i % 6 == 5 else "sliding_attention"} for i in range(48)]


@pytest.mark.parametrize("depth", [6, 12, 24, 48])
def test_cutoff_preserves_48_visit_coordinates(depth):
    states = layout()
    index = {"run": {}, "source_visit_limit": depth}
    for visit in range(48):
        result = fitted_source_visits(index, states, states, visit)
        assert len(result) == 2 and max(result) < depth
        assert all(states[i]["type"] == states[visit]["type"] for i in result)
        if depth == 48:
            assert result == source_visits(states, states, visit)
    if depth == 6:
        assert fitted_source_visits(index, states, states, 47) == [5, 5]
    if depth == 24:
        assert fitted_source_visits(index, states, states, 47) == [23, 17]


def test_rejects_conflicting_or_unknown_cutoffs():
    states = layout()
    for index in [{"run": {}, "source_visit_limit": 18}, {"run": {"source_visit_limit": 24}, "source_visit_limit": 12}]:
        with pytest.raises((ValueError, AssertionError, RuntimeError)):
            fitted_source_visits(index, states, states, 0)
