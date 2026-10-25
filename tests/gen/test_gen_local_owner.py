"""The owning LocalGenerator (``LocalGenerator(spec, ...)``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.config.load import load_globals
from kvt.config.schema import SpeedConfig
from kvt.gen.base import GenRequest, GenResult
from kvt.gen.local import LocalGenerator
from kvt.models.base import Placement
from tests.fixtures.tiny_models import build

CPU = Placement(devices=("cpu",))
LOOP = load_globals().loop


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield tmp_path


def test_owning_local_generator(roots: Path) -> None:
    fx = build("qwen3", roots / "tiny")
    gen = LocalGenerator(fx.spec, placement=CPU, speed=SpeedConfig(cuda_graphs=False), loop=LOOP)
    assert gen.backend.identity() == {"kind": "hf"}
    out: list[GenResult] = []
    gen.run([GenRequest(row_id="r", prompt_ids=tuple(fx.ids(6, 1).tolist()), messages=None, thinking=False,
                        max_new=3, sampling=None, seed=0, stop_ids=frozenset())], out.append, done=frozenset())
    assert len(out) == 1 and out[0].gen_tokens == 3
    gen.close()
    with pytest.raises(RuntimeError, match="closed"):
        gen.run([], out.append, done=frozenset())
