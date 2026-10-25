"""``kvt.fit.stage2_data`` under TP: the tokcache npz keeps every Example field (``head`` included), and every rank
gets rank 0's examples even when its own build would differ (CPU, gloo, 2 spawned ranks)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from tests.tp.launch import spawn


def _data(head: int):  # noqa: ANN202
    from kvt.data.base import Example
    from kvt.train.base import Stage2Data

    ex = [Example(id=f"e{i}", prefix=(1, 2, 3, 4), cont=(5, 6), thinking=bool(i), group="g", head=head,
                  loss_rows=(True, False) if i else None, source_prefix=(7, 8, 9, 10) if i == 2 else None)
          for i in range(3)]
    return Stage2Data(kind="selfstudy", train=tuple(ex[:2]), heldout=tuple(ex[2:]), inputs_key="k", sha="s",
                      notes={"n": 1})


def test_examples_npz_round_trip_keeps_every_field() -> None:
    from kvt import fit

    for head in (0, 3):
        data = _data(head)
        assert fit._read_examples(np.load(io.BytesIO(fit._examples_npz(data)))) == data


def _rank(rank: int, cached: bool) -> list[int]:
    from kvt import fit

    fit._examples_key = lambda fi: "tpkey" if cached else None
    fit._build_stage2_data = lambda fi: _data(3 if rank == 0 else 0)
    first = fit.stage2_data(None)    # type: ignore[arg-type]
    again = fit.stage2_data(None)    # type: ignore[arg-type]  # cached: read back from the npz
    return [e.head for e in (*first.train, *first.heldout, *again.train, *again.heldout)]


@pytest.mark.parametrize("cached", [False, True])
def test_every_rank_gets_rank0_examples(cached: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    assert spawn(_rank, 2, "gloo", cached) == [[3] * 6, [3] * 6]
