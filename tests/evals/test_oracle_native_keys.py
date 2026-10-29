"""``ArmId.native_slots`` (``JobConfig.oracle_native``) keys: the improve rounds' oracle arms on
``map:sup1k_s1_tok`` (map digest 238e90980ecc054f) for gsminf@on. Unset keeps the plain map's key (f736244ba34240e3);
``("k", "v")`` keeps round 1's natkv key (5466acbe3e36d7f6); ``("k",)`` and ``("v",)`` (round 3) get keys of their own."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId, oracle_label, rerun_label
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


def test_gemma_rerun_tag_gets_its_own_key(gemma_keys: dict) -> None:
    """fixmaps R1: ``JobConfig.rerun_tag`` (``ArmId.rerun_tag``) re-decodes the canonical Gemma map on HF under a
    fresh key; the plain / oracle keys stay as they were."""
    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    tagged = replace(base, label=rerun_label(base.label, "hf"), rerun_tag="hf")
    assert tagged.label == "map:sup1k_tad_nu4_p128_tok+rerun-hf" and tagged.entry == "sup1k_tad_nu4_p128_tok"
    key = result_key(arm=arm_fields(tagged, ctx.models), **kw)
    assert key not in set(gemma_keys.values())
    assert gemma_keys[("k_g",)] == "dcfba7d3da504962"
    with pytest.raises(ValueError):
        replace(base, rerun_tag="HF!")


def test_qwen_canonical_s2_key_unchanged() -> None:
    """The canonical Qwen stage-2 map ``sup1k_s2_tok`` (run key bde6c40991a72115, digest fedaf565543273da) on
    gsminf@on keeps cf78246b4417fa90."""
    ctx = config_context((PAIR,), ("sup1k_s2_tok",))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    arm = ArmId(kind="mapped", label="map:sup1k_s2_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=PAIR, map_digest="fedaf565543273da", map_dtype=spec.map_dtype,
                map_run_key="bde6c40991a72115")
    key = result_key(arm=arm_fields(arm, ctx.models), spec=spec, bench_version=bench(spec.bench).version,
                     items="eval", sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    assert key == "cf78246b4417fa90"
