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


def test_blend_none_keeps_keys_and_blend_gets_its_own(keys: dict) -> None:
    """``ArmId.native_blend`` (fixq round 2): unset keeps the natkv key; 0.5 gets a key and label of its own."""
    ctx = config_context((PAIR,), ("sup1k_s1_tok",))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    base = ArmId(kind="mapped", label="map:sup1k_s1_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=PAIR, map_digest="238e90980ecc054f", map_dtype=spec.map_dtype,
                 map_run_key="8c0caac26d6ecfb6")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    slots = ("k", "v")
    plain = replace(base, label=oracle_label(base.label, slots, None), native_slots=slots, native_blend=None)
    half = replace(base, label=oracle_label(base.label, slots, 0.5), native_slots=slots, native_blend=0.5)
    assert result_key(arm=arm_fields(plain, ctx.models), **kw) == "5466acbe3e36d7f6"
    k_half = result_key(arm=arm_fields(half, ctx.models), **kw)
    assert k_half not in set(keys.values())
    assert half.label == "map:sup1k_s1_tok+natkv@e0.5" and half.entry == "sup1k_s1_tok"
    with pytest.raises(ValueError):
        replace(base, native_blend=0.5)          # a blend needs native slots
    with pytest.raises(ValueError):
        replace(half, native_blend=1.0)          # 0 < e < 1


def test_swap_none_keeps_keys_and_swap_gets_its_own(keys: dict) -> None:
    """``ArmId.native_swap`` (fixq round 3): unset keeps the natkv / blend keys; each swap gets its own key and label;
    a swap with a blend, without native slots, or of an unknown kind is refused."""
    ctx = config_context((PAIR,), ("sup1k_s1_tok",))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    base = ArmId(kind="mapped", label="map:sup1k_s1_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=PAIR, map_digest="238e90980ecc054f", map_dtype=spec.map_dtype,
                 map_run_key="8c0caac26d6ecfb6")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    slots = ("k", "v")
    plain = replace(base, label=oracle_label(base.label, slots), native_slots=slots, native_swap=None)
    assert result_key(arm=arm_fields(plain, ctx.models), **kw) == "5466acbe3e36d7f6"
    got = set()
    for mode in ("norm", "dir", "norm_c", "dir_c"):
        arm = replace(base, label=oracle_label(base.label, slots, None, mode), native_slots=slots, native_swap=mode)
        assert arm.label == f"map:sup1k_s1_tok+natkv@{mode}" and arm.entry == "sup1k_s1_tok"
        got.add(result_key(arm=arm_fields(arm, ctx.models), **kw))
    assert len(got) == 4 and not got & set(keys.values())
    with pytest.raises(ValueError):
        replace(base, native_swap="norm")                                    # needs native slots
    with pytest.raises(ValueError):
        replace(plain, native_swap="bogus")                                  # unknown kind
    with pytest.raises(ValueError):
        replace(plain, native_swap="scale")                                  # scale needs tau
    with pytest.raises(ValueError):
        replace(plain, native_swap="norm", native_blend=0.5)                 # not with a blend


def test_swap_job_config_refuses_blend_and_unknown() -> None:
    from kvt.config.schema import JobConfig
    ok = dict(pair=PAIR, maps=["sup1k_s2_tok"], arms=["map:sup1k_s2_tok"], evals=["gsminf"], think=["on"])
    JobConfig(**ok, oracle_native=("k", "v"), oracle_swap="norm_c")
    for bad in ({"oracle_swap": "norm_c"}, {"oracle_native": ["k", "v"], "oracle_swap": "x"},
                {"oracle_native": ["k", "v"], "oracle_swap": "dir", "oracle_blend": 0.5}):
        with pytest.raises(Exception):
            JobConfig(**ok, **bad)


def test_swap_rows_math() -> None:
    """``bridge.swap_rows``: dir of x = nat is nat; norm∘dir has the native norm and direction; the ``_c`` swaps are
    idempotent on native rows; norm keeps the mapped direction at the native norm."""
    import torch

    from kvt.maps.bridge import swap_rows

    g = torch.Generator().manual_seed(0)
    nat = torch.randn(1, 50, 4 * 8, generator=g) + 0.7
    x = 0.6 * nat + 0.4 * torch.randn(1, 50, 4 * 8, generator=g)
    h = lambda t: t.reshape(1, 50, 4, 8)  # noqa: E731
    assert torch.allclose(swap_rows(nat, nat, "dir", 4), nat, atol=1e-5)
    both = swap_rows(swap_rows(x, nat, "dir", 4), nat, "norm", 4)
    assert torch.allclose(both, nat, atol=1e-4)
    for m in ("norm_c", "dir_c", "norm", "dir"):
        assert torch.allclose(swap_rows(nat, nat, m, 4), nat, atol=1e-4)
    n = swap_rows(x, nat, "norm", 4)
    assert torch.allclose(h(n).norm(dim=-1), h(nat).norm(dim=-1), atol=1e-4)
    cos = torch.nn.functional.cosine_similarity(h(n), h(x), dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)
    d = swap_rows(x, nat, "dir", 4)
    assert torch.allclose(h(d).norm(dim=-1), h(x).norm(dim=-1), atol=1e-4)
    mu = h(nat).mean(1, keepdim=True)
    nc = h(swap_rows(x, nat, "norm_c", 4)) - mu
    assert torch.allclose(nc.norm(dim=-1), (h(nat) - mu).norm(dim=-1), atol=1e-4)


def test_scale_tau_keys(keys: dict) -> None:
    """``ArmId.native_tau`` (fixq round 4, swap ``scale``): the plain s2 map, natkv, blend and the R3 swap keys stay
    unchanged; each tau gets a key and label of its own; tau without scale, scale without tau, or tau <= 0 refused."""
    ctx = config_context((PAIR,), ("sup1k_s2_tok",))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    s1 = ArmId(kind="mapped", label="map:sup1k_s1_tok", model=pair.receiver, backend=BackendId(kind="hf"),
               source=pair.source, pair=PAIR, map_digest="238e90980ecc054f", map_dtype=spec.map_dtype,
               map_run_key="8c0caac26d6ecfb6")
    nkv = ("k", "v")
    s1kv = replace(s1, label=oracle_label(s1.label, nkv), native_slots=nkv)
    assert result_key(arm=arm_fields(s1kv, ctx.models), **kw) == "5466acbe3e36d7f6"
    s2 = ArmId(kind="mapped", label="map:sup1k_s2_tok", model=pair.receiver, backend=BackendId(kind="hf"),
               source=pair.source, pair=PAIR, map_digest="fedaf565543273da", map_dtype=spec.map_dtype,
               map_run_key="bde6c40991a72115")
    old = {"s2": (s2, "cf78246b4417fa90"),
           "e.5": (replace(s2, label=oracle_label(s2.label, nkv, 0.5), native_slots=nkv, native_blend=0.5),
                   "5a6bf6ecf485f40c"),
           "e.75": (replace(s2, label=oracle_label(s2.label, nkv, 0.75), native_slots=nkv, native_blend=0.75),
                    "986a553dc199c315"),
           "norm_c": (replace(s2, label=oracle_label(s2.label, nkv, None, "norm_c"), native_slots=nkv,
                              native_swap="norm_c"), "0b668895ad5d8048"),
           "dir_c": (replace(s2, label=oracle_label(s2.label, nkv, None, "dir_c"), native_slots=nkv,
                             native_swap="dir_c"), "4c0be5839b736b5e")}
    for name, (arm, want) in old.items():
        assert result_key(arm=arm_fields(arm, ctx.models), **kw) == want, name
    got = {}
    for tau in (1.25, 1.5):
        arm = replace(s2, label=oracle_label(s2.label, ("k",), None, "scale", tau), native_slots=("k",),
                      native_swap="scale", native_tau=tau)
        assert arm.label == f"map:sup1k_s2_tok+natk@x{tau:g}" and arm.entry == "sup1k_s2_tok"
        got[tau] = result_key(arm=arm_fields(arm, ctx.models), **kw)
    assert len(set(got.values())) == 2 and not set(got.values()) & {w for _, w in old.values()}
    k_only = replace(s2, label=oracle_label(s2.label, ("k",)), native_slots=("k",))
    with pytest.raises(ValueError):
        replace(k_only, native_tau=1.25)                                     # tau without scale
    with pytest.raises(ValueError):
        replace(k_only, native_swap="norm", native_tau=1.25)                 # tau with another swap
    with pytest.raises(ValueError):
        replace(k_only, native_swap="scale", native_tau=0.0)                 # tau > 0


def test_scale_job_config() -> None:
    from kvt.config.schema import JobConfig
    ok = dict(pair=PAIR, maps=["sup1k_s2_tok"], arms=["map:sup1k_s2_tok"], evals=["gsminf"], think=["on"])
    JobConfig(**ok, oracle_native=("k",), oracle_swap="scale", oracle_tau=1.25)
    for bad in ({"oracle_native": ["k"], "oracle_swap": "scale"},                        # tau required
                {"oracle_native": ["k"], "oracle_swap": "norm", "oracle_tau": 1.25},    # only with scale
                {"oracle_native": ["k"], "oracle_tau": 1.25},
                {"oracle_native": ["k"], "oracle_swap": "scale", "oracle_tau": -1.0}):
        with pytest.raises(Exception):
            JobConfig(**ok, **bad)


def test_swap_rows_scale() -> None:
    import torch

    from kvt.maps.bridge import swap_rows

    x = torch.randn(1, 7, 16, dtype=torch.bfloat16)
    nat = torch.full_like(x, float("nan"))                                    # unused by scale
    out = swap_rows(x, nat, "scale", 2, 1.5).to(x.dtype)
    assert torch.equal(out, (1.5 * x.float()).to(x.dtype))
    with pytest.raises(ValueError):
        swap_rows(x, nat, "scale", 2)


def test_native_layers_keys_and_splice() -> None:
    """``ArmId.native_layers`` (``JobConfig.oracle_layers``): unset keeps the s2 / natkv / e.5 keys; the shallow
    (3-31) and deep (35-63) bands get keys and labels of their own; ``_put_native`` splices only those layers."""
    import torch

    from kvt.config.schema import JobConfig
    from kvt.maps.bridge import _put_native

    ctx = config_context((PAIR,), ("sup1k_s2_tok",))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    s2 = ArmId(kind="mapped", label="map:sup1k_s2_tok", model=pair.receiver, backend=BackendId(kind="hf"),
               source=pair.source, pair=PAIR, map_digest="fedaf565543273da", map_dtype=spec.map_dtype,
               map_run_key="bde6c40991a72115")
    nkv = ("k", "v")
    e5 = replace(s2, label=oracle_label(s2.label, nkv, 0.5), native_slots=nkv, native_blend=0.5)
    old = {"cf78246b4417fa90", "5a6bf6ecf485f40c"}
    assert {result_key(arm=arm_fields(a, ctx.models), **kw) for a in (s2, e5)} == old
    got = set()
    for band in (tuple(range(3, 32, 4)), tuple(range(35, 64, 4))):
        arm = replace(s2, label=oracle_label(s2.label, nkv, layers=band), native_slots=nkv, native_layers=band)
        assert arm.label == "map:sup1k_s2_tok+natkv@L" + "_".join(map(str, band)) and arm.entry == "sup1k_s2_tok"
        got.add(result_key(arm=arm_fields(arm, ctx.models), **kw))
    assert len(got) == 2 and not got & old
    for bad in ({"native_layers": (3,)}, {"native_slots": nkv, "native_layers": ()},
                {"native_slots": nkv, "native_layers": (7, 3)}, {"native_slots": nkv, "native_layers": (-1,)}):
        with pytest.raises(ValueError):
            replace(s2, **bad)
    ok = dict(pair=PAIR, maps=["sup1k_s2_tok"], arms=["map:sup1k_s2_tok"], evals=["gsminf"], think=["on"])
    assert JobConfig(**ok, oracle_native=nkv, oracle_layers=[3, 7]).oracle_layers == (3, 7)
    for bad in ({"oracle_layers": [3]}, {"oracle_native": nkv, "oracle_layers": [3, 3]}):
        with pytest.raises(Exception):
            JobConfig(**ok, **bad)
    mapped = {"k": [None, torch.zeros(1, 4, 2), None, torch.zeros(1, 4, 2)]}
    native = {"k": [None, torch.ones(1, 6, 2), None, torch.ones(1, 6, 2)]}
    _put_native(mapped, native, layers=frozenset({3}))
    assert mapped["k"][1].abs().sum() == 0 and torch.equal(mapped["k"][3], torch.ones(1, 4, 2))
