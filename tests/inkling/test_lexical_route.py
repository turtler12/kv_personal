import pytest

from scripts.inkling_lexical_route import route


def test_concentration_uses_partial_cell_mass_and_rejects_uniform_evidence():
    cells = [dict(range=[0, 512], score=3), dict(range=[512, 1024], score=1)]
    assert route(cells, [[0, 512]], 0, 1024)["route"] == "transfer"
    partial = route(cells, [[256, 768]], 0, 1024)
    assert partial["route"] == "native" and partial["lexical_score_mass"] == pytest.approx(0.5)
    assert route([dict(range=[0, 1024], score=0)], [[0, 512]], 0, 1024)["route"] == "native"
    assert route([], [], 12, 100)["reason"] == "short"
