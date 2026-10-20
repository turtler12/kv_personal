"""The parity report (``kvt/gen/parity.py``) and the owning LocalGenerator (``LocalGenerator(spec, ...)``)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.gen.base import GenRequest, GenResult, make_generator
from kvt.gen.local import LocalGenerator
from kvt.gen.parity import parity_report, turn_nll
from kvt.models.base import Placement
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig
from tests.fixtures.tiny_models import build

CPU = Placement(devices=("cpu",))


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield tmp_path


def _greedy(a, prompts: dict[str, list[int]], n: int) -> dict[str, GenResult]:  # noqa: ANN001
    out: dict[str, GenResult] = {}
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(cuda_graphs=False))
    gen.run([GenRequest(row_id=k, prompt_ids=tuple(p), messages=None, thinking=False, max_new=n, sampling=None,
                        seed=0, stop_ids=frozenset()) for k, p in prompts.items()],
            lambda r: out.__setitem__(r.row_id, r), done=frozenset())
    return out


def test_turn_nll_matches_full_forward() -> None:
    a = FakeAdapter.build(FakeConfig(family="gqa", seed=3))
    prompt, turn = [5, 9, 11, 7], [13, 4, 22]
    ids = torch.tensor([prompt + turn])
    out = a.forward(ids, a.new_cache(), position_ids=torch.arange(ids.shape[1])[None], logits_to_keep=0)
    logp = torch.log_softmax(out.logits[0].float(), -1)
    want = -sum(float(logp[len(prompt) - 1 + i, t]) for i, t in enumerate(turn)) / len(turn)
    assert turn_nll(a, prompt, turn) == pytest.approx(want, rel=1e-5)


def test_parity_report(tmp_path: Path) -> None:
    a = FakeAdapter.build(FakeConfig(family="gqa", seed=3))
    prompts = {"a": [5, 9, 11], "b": [6, 7, 8, 12]}
    local = _greedy(a, prompts, 5)
    remote = [replace(r, prompt_tokens=len(prompts[k]) + (1 if k == "b" else 0),
                      served={"slug": "x/y-1", "provider": "P", "quantization": "fp8"}) for k, r in local.items()]
    rep = parity_report(a, local=list(local.values()), remote=remote, prompts=prompts, out=tmp_path / "p.json")
    assert rep["nll_gap"] == pytest.approx(0.0, abs=1e-6)
    assert rep["prompt_tokens_equal"] == 1 and rep["prompt_tokens_compared"] == 2
    assert rep["served"] == ["x/y-1@P"]
    assert json.loads((tmp_path / "p.json").read_text())["format"] == "kvt-parity-v1"


def test_owning_local_generator(roots: Path) -> None:
    fx = build("qwen3", roots / "tiny")
    from kvt.config.schema import BackendId

    gen = make_generator(fx.spec, BackendId(kind="hf"), placement=CPU, speed=SpeedConfig(cuda_graphs=False))
    assert isinstance(gen, LocalGenerator) and gen.backend.identity() == {"kind": "hf"}
    out: list[GenResult] = []
    gen.run([GenRequest(row_id="r", prompt_ids=tuple(fx.ids(6, 1).tolist()), messages=None, thinking=False,
                        max_new=3, sampling=None, seed=0, stop_ids=frozenset())], out.append, done=frozenset())
    assert len(out) == 1 and out[0].gen_tokens == 3
    gen.close()
    with pytest.raises(RuntimeError, match="closed"):
        gen.run([], out.append, done=frozenset())
