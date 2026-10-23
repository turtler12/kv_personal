"""RoPE contract (DECISIONS #24 R3 / R6, ``scratchpads/cleanup/rope_audit.md`` section 4) for every tiny family:

* the load-time self-check (:meth:`ModelAdapter.rope_selfcheck`) passes on the real adapter with the position-shift
  check at P = 20000 (layer-0 content stripped from a prefill at 0..7 equals the one stripped from P..P+7), so a wrong
  convention, theta, rotary width or scaling cannot cancel out the way it does in a strip / re-apply round trip;
* the check FAILS when the live rotary module's frequencies are off by 1% (static and functional parts separately);
* length-dependent rope types (dynamic NTK, longrope) are refused by the adapters' ``cache_spec_for``.

The functional checks need ``to_slots(cache, positions=...)`` (B2); adapters that do not take ``positions`` yet xfail
with that reason (the R2 adapter agents add it).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.models import registry
from kvt.models.base import ModelAdapter, Placement
from kvt.models.rope import RopeConfigError, RopeSelfCheckError, live_rotary
from tests.fixtures.tiny_models import TINY, build

CPU = Placement(devices=("cpu",))
SHIFT_P = 20000


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny_selfcheck")


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


_ADAPTERS: dict[str, ModelAdapter] = {}


def _adapter(name: str, root: Path) -> ModelAdapter:
    if name not in _ADAPTERS:
        fx = build(name, root)
        cls = registry.adapter_class(fx.spec.adapter)
        try:
            _ADAPTERS[name] = cls.load(fx.spec, CPU)
        except NotImplementedError as e:
            pytest.skip(f"{cls.__name__}.load: {e}")
    a = _ADAPTERS[name]
    if "positions" not in inspect.signature(type(a).to_slots).parameters:
        pytest.xfail(f"{type(a).__name__}.to_slots has no positions argument yet (B2, R2 adapter agents)")
    return a


@pytest.mark.parametrize("name", TINY)
def test_selfcheck_passes_with_a_far_position_shift(name: str, tiny_root: Path, roots: Path) -> None:
    a = _adapter(name, tiny_root)
    report = a.rope_selfcheck(position=SHIFT_P)
    assert report["position"] == SHIFT_P
    slots = report["slots"]
    assert set(slots) == {s.name for s in a.cache.slots if s.rope is not None}
    for got in slots.values():
        assert got["shift_err"] <= 2e-2 and got["round_trip_err"] <= 1e-2
        assert len(got["rope"]["inv_freq_sha"]) == 12
    assert a.rope_selfcheck()["position"] >= a.spec.context_max - 8   # the default P runs past the model's window


@pytest.mark.parametrize("name", ["qwen3", "mistral3", "glm4_moe_lite"])
def test_selfcheck_catches_wrong_frequencies(name: str, tiny_root: Path, roots: Path) -> None:
    """A model whose rotary module rotates 1% faster than the spec: the static comparison fails, and so does the
    functional position-shift check on its own (the codec keeps the spec's frequencies)."""
    a = _adapter(name, tiny_root)
    rot = live_rotary(a.model)
    assert rot is not None
    saved = rot.inv_freq.clone()
    try:
        rot.inv_freq.mul_(1.01)
        with pytest.raises(RopeSelfCheckError, match="inv_freq"):
            a.rope_selfcheck(position=SHIFT_P)
        with pytest.raises(RopeSelfCheckError, match="positions 0 vs"):
            a.rope_selfcheck(position=SHIFT_P, static=False)
    finally:
        rot.inv_freq.copy_(saved)
    a.rope_selfcheck(position=SHIFT_P)


def _qwen3(rope_parameters: dict, **kw: object):
    from transformers import Qwen3Config

    return Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=2,
                       max_position_embeddings=32, rope_parameters=rope_parameters, **kw)


LENGTH_DEPENDENT = {
    "dynamic": {"rope_type": "dynamic", "rope_theta": 1e4, "factor": 2.0},
    "longrope": {"rope_type": "longrope", "rope_theta": 1e4, "short_factor": [1.0] * 8, "long_factor": [2.0] * 8,
                 "original_max_position_embeddings": 16},
}


@pytest.mark.parametrize("rope_type", sorted(LENGTH_DEPENDENT))
def test_length_dependent_rope_refused_by_the_adapter(rope_type: str) -> None:
    cls = registry.adapter_class("gqa")
    cfg = _qwen3(dict(LENGTH_DEPENDENT[rope_type]))
    spec = SimpleNamespace(name=f"tiny-{rope_type}", rope={"k": "half", "v": "none"},
                           geometry={"layers": 2, "kv_heads": 2, "head_dim": 16}, weights="bf16")
    with pytest.raises(RopeConfigError, match=f"'{rope_type}' is not static"):
        cls.cache_spec_for(spec, cfg)  # type: ignore[arg-type]


def test_static_check_compares_bitwise() -> None:
    """The static part is bitwise: a codec built from the spec equals the live module exactly (fp32 inv_freq)."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    from kvt.models.rope import RotaryCodec, rope_spec

    cfg = _qwen3({"rope_type": "default", "rope_theta": 1e6})
    rot = Qwen3RotaryEmbedding(cfg)
    codec = RotaryCodec(rope_spec("half", cfg), 16)
    assert rot.inv_freq.dtype == torch.float32 and torch.equal(codec.inv_freq, rot.inv_freq)
