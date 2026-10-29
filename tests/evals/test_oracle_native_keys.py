"""``ArmId.native_slots`` (``JobConfig.oracle_native``) keys: the improve rounds' oracle arms on
``map:sup1k_s1_tok`` (map digest 238e90980ecc054f) for gsminf@on. Unset keeps the plain map's key (f736244ba34240e3);
``("k", "v")`` keeps round 1's natkv key (5466acbe3e36d7f6); ``("k",)`` and ``("v",)`` (round 3) get keys of their own."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId, oracle_label
from kvt.evals.benches import bench
from kvt.fit import config_context

PAIR = "qwen3.5-4b__qwen3.8-27b"


@pytest.fixture(scope="module")
def keys() -> dict[tuple[str, ...] | None, str]:
    ctx = config_context((PAIR,), ("sup1k_s1_tok",))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    base = ArmId(kind="mapped", label="map:sup1k_s1_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=PAIR, map_digest="238e90980ecc054f", map_dtype=spec.map_dtype,
                 map_run_key="8c0caac26d6ecfb6")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    out = {}
    for slots in (None, ("k", "v"), ("k",), ("v",)):
        arm = base if slots is None else replace(base, label=oracle_label(base.label, slots), native_slots=slots)
        out[slots] = result_key(arm=arm_fields(arm, ctx.models), **kw)
    return out


def test_plain_and_natkv_keys_unchanged(keys: dict) -> None:
    assert keys[None] == "f736244ba34240e3"
    assert keys[("k", "v")] == "5466acbe3e36d7f6"


def test_single_slot_oracles_have_their_own_keys(keys: dict) -> None:
    assert len(set(keys.values())) == 4


def test_oracle_labels() -> None:
    assert oracle_label("map:sup1k_s1_tok", ("k",)) == "map:sup1k_s1_tok+natk"
    assert oracle_label("map:sup1k_s1_tok", ("v",)) == "map:sup1k_s1_tok+natv"


GEMMA = "gemma-4-e4b__gemma-4-31b"


@pytest.fixture(scope="module")
def gemma_keys() -> dict[tuple[str, ...] | None, str]:
    """Round 6: ``map:sup1k_tad_nu4_p128_tok`` (run key b8437603d47f1de5, digest c9fc4926a5bb48a8) on docmath@on."""
    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    out = {}
    for slots in (None, ("k_g",), ("k_sw", "v_sw")):
        arm = base if slots is None else replace(base, label=oracle_label(base.label, slots), native_slots=slots)
        out[slots] = result_key(arm=arm_fields(arm, ctx.models), **kw)
    return out


def test_gemma_plain_map_key_unchanged(gemma_keys: dict) -> None:
    assert gemma_keys[None] == "1990f8c611b643f6"


def test_gemma_layer_type_oracles_have_their_own_keys(gemma_keys: dict) -> None:
    assert len(set(gemma_keys.values())) == 3


@pytest.fixture(scope="module")
def gemma_mix_keys() -> dict[float | None, str]:
    """fixmaps-gemma round 2: the natk_g oracle blended toward native (``ArmId.native_mix``); 1.0 / None = natg."""
    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    out = {}
    for mix in (None, 1.0, 0.5, 0.75):
        arm = replace(base, label=oracle_label(base.label, ("k_g",), mix), native_slots=("k_g",), native_mix=mix)
        out[mix] = result_key(arm=arm_fields(arm, ctx.models), **kw)
    return out


def test_gemma_natg_key_unchanged_by_mix(gemma_mix_keys: dict) -> None:
    assert gemma_mix_keys[None] == gemma_mix_keys[1.0] == "dcfba7d3da504962"


def test_gemma_mix_keys_distinct(gemma_mix_keys: dict) -> None:
    assert len({gemma_mix_keys[None], gemma_mix_keys[0.5], gemma_mix_keys[0.75]}) == 3


def test_mix_labels() -> None:
    assert oracle_label("map:m", ("k_g",), 0.5) == "map:m+natk_g@0.5"
    assert oracle_label("map:m", ("k_g",), 0.75) == "map:m+natk_g@0.75"
    assert oracle_label("map:m", ("k_g",), 1.0) == oracle_label("map:m", ("k_g",)) == "map:m+natk_g"


def test_put_native_mix() -> None:
    import torch

    from kvt.maps.bridge import _put_native

    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 5, 8, generator=g).to(torch.bfloat16)
    nat = torch.randn(1, 7, 8, generator=g).to(torch.bfloat16)   # longer: the splice takes its tail rows
    tail = nat[:, 2:]
    one, half, err = {"k_g": [None, x]}, {"k_g": [None, x]}, {}
    _put_native(one, {"k_g": [None, nat]}, 1.0)
    assert torch.equal(one["k_g"][1], tail) and one["k_g"][0] is None
    plain = {"k_g": [None, x]}
    _put_native(plain, {"k_g": [None, nat]})
    assert torch.equal(plain["k_g"][1], one["k_g"][1])
    _put_native(half, {"k_g": [None, nat]}, 0.5, err)
    mid = ((x.float() + tail.float()) / 2).to(torch.bfloat16)
    assert torch.equal(half["k_g"][1], mid)
    a, b, c = err[("k_g", 1)]
    assert abs((a / b) ** 0.5 - 0.5) < 0.02 and c > 0
