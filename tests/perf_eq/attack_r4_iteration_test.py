"""Round-4 adversarial checks of the memory-portable nu sweep (CPU): a sweep killed mid-pass and resumed with a
DIFFERENT device room (so the maps fall into other held-out groups: another GPU, or other free memory after a
restart) gives the uninterrupted sweep's table bitwise; a stale group checkpoint is never trusted for other maps."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt.methods import nrmse
from tests.perf_eq.iteration_r4_nu_sweep_test import _sweep


def _table(rows):  # noqa: ANN001, ANN202
    return [(r.nu, r.rec, r.heldout.sums, r.heldout.nlls, r.heldout.invalid, r.heldout.digest) for r in rows]


@pytest.mark.parametrize(("first", "second"), [(0, None), (None, 0)])
@pytest.mark.parametrize("intercept", [{"*": "none"}, {"*": "auto"}])
def test_killed_sweep_resumed_with_other_grouping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  first: int | None, second: int | None, intercept: dict) -> None:
    real = nrmse._accumulate
    calls = {"n": 0}

    def counting(*a, **k):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        return real(*a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(nrmse, "_accumulate", counting)
        ref, _ = _sweep(tmp_path / "ref", "gqa", intercept, (2, 1), None, monkeypatch)
    kill, calls["n"] = calls["n"] // 2 + 1, 0

    def dying(*a, **k):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == kill:                 # inside a later doc / group, after a checkpoint was written
            raise RuntimeError("killed")
        return real(*a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(nrmse, "_accumulate", dying)
        with pytest.raises(RuntimeError, match="killed"):
            _sweep(tmp_path / "run", "gqa", intercept, (2, 1), first, monkeypatch)
    got, _ = _sweep(tmp_path / "run", "gqa", intercept, (2, 1), second, monkeypatch)
    assert _table(got) == _table(ref)
    for a, b in zip(got, ref, strict=True):
        assert a.map.digest() == b.map.digest()
