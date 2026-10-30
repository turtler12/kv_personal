"""``ArmId.native_slots`` (``JobConfig.oracle_native``) keys: the improve rounds' oracle arms on
``map:sup1k_s1_tok`` (map digest 238e90980ecc054f) for gsminf@on. Unset keeps the plain map's key (f736244ba34240e3);
``("k", "v")`` keeps round 1's natkv key (5466acbe3e36d7f6); ``("k",)`` and ``("v",)`` (round 3) get keys of their own."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId, gain_label, gain_layers_label, oracle_label, rerun_label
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
    plain = replace(base, label=oracle_label(base.label, slots), native_slots=slots, native_blend=None)
    half = replace(base, label=oracle_label(base.label, slots, blend=0.5), native_slots=slots, native_blend=0.5)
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
        arm = replace(base, label=oracle_label(base.label, slots, swap=mode), native_slots=slots, native_swap=mode)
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
           "e.5": (replace(s2, label=oracle_label(s2.label, nkv, blend=0.5), native_slots=nkv, native_blend=0.5),
                   "5a6bf6ecf485f40c"),
           "e.75": (replace(s2, label=oracle_label(s2.label, nkv, blend=0.75), native_slots=nkv, native_blend=0.75),
                    "986a553dc199c315"),
           "norm_c": (replace(s2, label=oracle_label(s2.label, nkv, swap="norm_c"), native_slots=nkv,
                              native_swap="norm_c"), "0b668895ad5d8048"),
           "dir_c": (replace(s2, label=oracle_label(s2.label, nkv, swap="dir_c"), native_slots=nkv,
                             native_swap="dir_c"), "4c0be5839b736b5e")}
    for name, (arm, want) in old.items():
        assert result_key(arm=arm_fields(arm, ctx.models), **kw) == want, name
    got = {}
    for tau in (1.25, 1.5):
        arm = replace(s2, label=oracle_label(s2.label, ("k",), swap="scale", tau=tau), native_slots=("k",),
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


@pytest.fixture(scope="module")
def gemma_op_keys() -> dict[str, str]:
    """fixmaps-gemma round 3: the natk_g oracle's per-(token, head) swap ops (``ArmId.native_op`` / ``native_tau``)."""
    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    out = {}
    for name, mix, op, tau in (("natg", None, None, None), ("blend", None, "blend", None),
                               ("mix.5", 0.5, None, None), ("mix.75", 0.75, None, None),
                               ("norm", None, "norm", None), ("dir", None, "dir", None),
                               ("norm_c", None, "norm_c", None), ("dir_c", None, "dir_c", None),
                               ("x1.1", None, "scale", 1.1), ("x1.25", None, "scale", 1.25),
                               ("x1.5", None, "scale", 1.5)):
        arm = replace(base, label=oracle_label(base.label, ("k_g",), mix, op, tau), native_slots=("k_g",),
                      native_mix=mix, native_op=op, native_tau=tau)
        out[name] = result_key(arm=arm_fields(arm, ctx.models), **kw)
    return out


def test_gemma_op_old_keys_unchanged(gemma_op_keys: dict) -> None:
    assert gemma_op_keys["natg"] == gemma_op_keys["blend"] == "dcfba7d3da504962"
    assert gemma_op_keys["mix.5"] == "04eb2d80c142d20a"
    assert gemma_op_keys["mix.75"] == "0e1afe08efa9e6bf"


def test_gemma_op_keys_distinct(gemma_op_keys: dict) -> None:
    assert len(set(gemma_op_keys.values())) == len(gemma_op_keys) - 1   # blend = natg


def test_op_labels() -> None:
    assert oracle_label("map:m", ("k_g",), None, "norm") == "map:m+natk_g@norm"
    assert oracle_label("map:m", ("k_g",), None, "dir_c") == "map:m+natk_g@dir_c"
    assert oracle_label("map:m", ("k_g",), None, "scale", 1.25) == "map:m+natk_g@x1.25"
    assert oracle_label("map:m", ("k_g",), None, "blend") == "map:m+natk_g"


def test_inconsistent_op_arms_rejected() -> None:
    base = dict(kind="mapped", label="m", model="r", backend=BackendId(kind="hf"), source="s", pair="p",
                map_digest="d", map_dtype="bf16", map_run_key="k")
    with pytest.raises(ValueError):
        ArmId(**base, native_op="norm")                       # no native slots
    with pytest.raises(ValueError):
        ArmId(**base, native_slots=("k_g",), native_op="bogus")
    with pytest.raises(ValueError):
        ArmId(**base, native_slots=("k_g",), native_op="norm", native_tau=1.5)
    with pytest.raises(ValueError):
        ArmId(**base, native_slots=("k_g",), native_op="norm", native_mix=0.5)
    ArmId(**base, native_slots=("k_g",), native_op="scale", native_tau=1.5)


def _toy(seed: int = 0, t: int = 6, h: int = 3, d: int = 8):
    import torch

    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(1, t, h * d, generator=g) * 0.7 + 0.3).to(torch.bfloat16)
    nat = (torch.randn(1, t + 2, h * d, generator=g) + 0.5).to(torch.bfloat16)   # longer: the tail is used
    return x, nat, nat[:, 2:], d


def _run(x, nat, op, tau=None, d=8):
    from kvt.maps.bridge import _put_native

    box = {"k_g": [None, x]}
    _put_native(box, {"k_g": [None, nat]}, op=op, tau=tau, head_dim={"k_g": d})
    return box["k_g"][1]


def _norms(x, d):
    return x.float().reshape(x.shape[0], x.shape[1], -1, d).norm(dim=-1)


def test_op_identities() -> None:
    import torch

    x, nat, tail, d = _toy()
    for op in ("norm", "dir", "norm_c", "dir_c"):   # the map equal to native: every swap gives native
        got = _run(tail.clone(), nat, op, d=d)
        assert torch.allclose(got.float(), tail.float(), atol=2e-2, rtol=2e-2), op
    assert torch.equal(_run(x, nat, "scale", 1.0, d), x)                       # tau 1: bitwise the map
    assert torch.equal(_run(x, nat, "scale", 1.5, d), (x.float() * 1.5).to(x.dtype))
    norm, dirn = _run(x, nat, "norm", d=d), _run(x, nat, "dir", d=d)
    assert torch.allclose(_norms(norm, d), _norms(tail, d), rtol=2e-2)         # |k'| = |k|
    assert torch.allclose(_norms(dirn, d), _norms(x, d), rtol=2e-2)            # |k'| = |k_hat|
    cos = torch.nn.functional.cosine_similarity
    xs, ns = x.float().reshape(1, 6, 3, d), tail.float().reshape(1, 6, 3, d)
    assert torch.allclose(cos(norm.float().reshape(1, 6, 3, d), xs, dim=-1), torch.ones(1, 6, 3), atol=1e-2)
    assert torch.allclose(cos(dirn.float().reshape(1, 6, 3, d), ns, dim=-1), torch.ones(1, 6, 3), atol=1e-2)
    mu = ns.mean(dim=1, keepdim=True)
    nc = _run(x, nat, "norm_c", d=d).float().reshape(1, 6, 3, d) - mu
    assert torch.allclose(nc.norm(dim=-1), (ns - mu).norm(dim=-1), rtol=2e-2, atol=2e-2)
    dc = _run(x, nat, "dir_c", d=d).float().reshape(1, 6, 3, d) - mu
    assert torch.allclose(dc.norm(dim=-1), (xs - mu).norm(dim=-1), rtol=2e-2, atol=2e-2)


@pytest.fixture(scope="module")
def gemma_gain_keys() -> dict[float | None, str]:
    """fixmaps-gemma round 4: a map-side gain on the mapped k_g rows (``ArmId.map_gain``); None = the plain map."""
    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    out = {}
    for g in (None, 1.25, 1.5, 2.0):
        arm = base if g is None else replace(base, label=gain_label(base.label, ("k_g",), g), map_gain=g,
                                             map_gain_slots=("k_g",))
        out[g] = result_key(arm=arm_fields(arm, ctx.models), **kw)
    return out


def test_gemma_gain_keys(gemma_gain_keys: dict, gemma_op_keys: dict) -> None:
    assert gemma_gain_keys[None] == "1990f8c611b643f6"
    assert len(set(gemma_gain_keys.values())) == 4
    assert gemma_op_keys["dir"] == "7c7eed8b750b3eca" and gemma_op_keys["x1.5"] == "fa11df575b5609d4"
    assert gemma_gain_keys[1.5] != gemma_op_keys["x1.5"]


def test_gain_labels_and_arm_checks() -> None:
    assert gain_label("map:m", ("k_g",), 1.5) == "map:m*k_g@x1.5"
    assert gain_label("map:m", ("k_g",), 2.0) == "map:m*k_g@x2"
    base = dict(kind="mapped", label="map:m*k_g@x1.5", model="r", backend=BackendId(kind="hf"), source="s",
                pair="p", map_digest="d", map_dtype="bf16", map_run_key="k")
    assert ArmId(**base, map_gain=1.5, map_gain_slots=("k_g",)).entry == "m"
    with pytest.raises(ValueError):
        ArmId(**base, map_gain=1.5)                                                  # no slots
    with pytest.raises(ValueError):
        ArmId(**base, map_gain=-1.0, map_gain_slots=("k_g",))
    with pytest.raises(ValueError):
        ArmId(**base, map_gain=1.5, map_gain_slots=("k_g",), native_slots=("k_g",))  # one knob per arm


def test_job_gain_checks() -> None:
    from kvt.config.schema import JobConfig

    kw = dict(pair="p", evals=("docmath",), think=("on",), arms=("map:m",))
    JobConfig(**kw, map_gain=1.5, map_gain_slots=("k_g",))
    for bad in (dict(map_gain=1.5), dict(map_gain_slots=("k_g",)), dict(map_gain=0.0, map_gain_slots=("k_g",)),
                dict(map_gain=1.5, map_gain_slots=("k_g",), oracle_native=("k_g",))):
        with pytest.raises(Exception):
            JobConfig(**kw, **bad)


def test_gain_scales_mapped_rows_only() -> None:
    """The gain scales only the named slot's mapped rows; the native head rows swapped in after stay unscaled."""
    from types import SimpleNamespace

    import torch

    from kvt.maps.bridge import HeadRows, _apply_gain, _put_head

    g = torch.Generator().manual_seed(1)
    k_g = torch.randn(1, 6, 8, generator=g).to(torch.bfloat16)
    k_sw = torch.randn(1, 6, 8, generator=g).to(torch.bfloat16)
    head = {"k_g": [None, torch.randn(1, 2, 8, generator=g).to(torch.bfloat16)],
            "k_sw": [torch.randn(1, 2, 8, generator=g).to(torch.bfloat16), None]}
    rec = SimpleNamespace(cache=SimpleNamespace(slots=[SimpleNamespace(name="k_g"), SimpleNamespace(name="k_sw")]))
    pos = torch.arange(6)

    def build(gain):
        box = {"k_g": [None, k_g], "k_sw": [k_sw, None]}
        _apply_gain(box, rec, gain, ("k_g",))
        _put_head(box, [HeadRows(slots=head, length=2)], pos)
        return box

    one, plain, x15 = build(1.0), build(None), build(1.5)
    assert torch.equal(one["k_g"][1], plain["k_g"][1]) and torch.equal(one["k_sw"][0], plain["k_sw"][0])
    assert torch.equal(plain["k_g"][1][:, 2:], k_g[:, 2:])                       # gain None: bitwise the map
    assert torch.equal(x15["k_g"][1][:, :2], head["k_g"][1])                     # head rows: native, unscaled
    assert torch.equal(x15["k_g"][1][:, 2:], (k_g[:, 2:].float() * 1.5).to(k_g.dtype))
    assert torch.equal(x15["k_sw"][0], plain["k_sw"][0])                         # other slots untouched
    with pytest.raises(ValueError):
        _apply_gain({"k_g": [k_g]}, rec, 1.5, ("v_g",))


def test_gemma_overlay_keys(gemma_gain_keys: dict, gemma_op_keys: dict) -> None:
    """fixmaps-gemma round 5: a map overlay (``ArmId.map_overlay``) keys apart; no overlay leaves every old key."""
    from kvt.maps.overlay import overlay_label

    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)
    assert result_key(arm=arm_fields(base, ctx.models), **kw) == "1990f8c611b643f6"
    over = [replace(base, label=overlay_label(base.label, s), map_overlay=s, map_overlay_path=f"/x/{p}")
            for s, p in (("0123456789abcdef", "a"), ("0123456789abcdef", "b"), ("fedcba9876543210", "a"))]
    ks = [result_key(arm=arm_fields(a, ctx.models), **kw) for a in over]
    assert ks[0] == ks[1] != ks[2]                                  # keyed by sha, not by path
    old = {"1990f8c611b643f6", "dcfba7d3da504962", "04eb2d80c142d20a", "0e1afe08efa9e6bf", "7c7eed8b750b3eca",
           "fa11df575b5609d4", "f20d8c068185c1c5"}
    assert old <= set(gemma_gain_keys.values()) | set(gemma_op_keys.values())
    assert not (set(ks) & (set(gemma_gain_keys.values()) | set(gemma_op_keys.values())))
    assert over[0].label == "map:sup1k_tad_nu4_p128_tok+kgmlp@01234567" and over[0].entry == "sup1k_tad_nu4_p128_tok"
    with pytest.raises(ValueError):
        replace(over[0], map_overlay_path=None)
    replace(over[0], map_gain=1.5, map_gain_slots=("k_g",))        # round 6: overlay + gain compose


def test_job_overlay_checks() -> None:
    from kvt.config.schema import JobConfig

    kw = dict(pair="p", evals=("docmath",), think=("on",), arms=("map:m",))
    JobConfig(**kw, map_overlay="/x.safetensors")
    JobConfig(**kw, map_overlay="/x.safetensors", map_gain=1.5, map_gain_slots=("k_g",))   # round 6: composes
    for bad in (dict(oracle_native=("k_g",)),):
        with pytest.raises(Exception):
            JobConfig(**kw, map_overlay="/x.safetensors", **bad)


def _toy_map():
    import torch

    from kvt.maps.artifact import SlotLayerMap, SlotMap

    g = torch.Generator().manual_seed(3)
    layers = [SlotLayerMap(target_layer=i, target_slot=s, inputs=((0, "k"), (1, "v")), heads=2,
                           W=torch.randn(12, 8, generator=g), x_mean=None, y_mean=None)
              for i in range(3) for s in ("k_g", "k_sw")]
    return SlotMap(source={"m": "s"}, receiver={"m": "r"}, n_target_layers=3, layers=tuple(layers), meta={})


def test_overlay_attach(tmp_path) -> None:
    """A zero-down overlay is bitwise the base; an overlay changes only its named (layer, k_g) maps."""
    import torch

    from kvt.maps.artifact import MlpResidual
    from kvt.maps.overlay import attach_file, overlay_sha, save_overlay

    sm = _toy_map()
    g = torch.Generator().manual_seed(4)
    src = {"k": [torch.randn(1, 5, 6, generator=g), torch.randn(1, 5, 6, generator=g)],
           "v": [torch.randn(1, 5, 6, generator=g), torch.randn(1, 5, 6, generator=g)]}

    def mlp(down_scale: float) -> MlpResidual:
        return MlpResidual(up=torch.randn(12, 16, generator=g), b1=torch.randn(16, generator=g),
                           down=torch.randn(16, 8, generator=g) * down_scale, activation="gelu_erf")

    base = sm.apply(src, dtype=torch.bfloat16)
    zero = save_overlay(tmp_path / "z.safetensors", {(1, "k_g"): mlp(0.0), (2, "k_g"): mlp(0.0)}, sm.digest())
    assert zero == overlay_sha(tmp_path / "z.safetensors") and len(zero) == 16
    z = attach_file(sm, tmp_path / "z.safetensors", zero).apply(src, dtype=torch.bfloat16)
    for s in base:
        for a, b in zip(base[s], z[s], strict=True):
            assert torch.equal(a, b)
    live = save_overlay(tmp_path / "l.safetensors", {(1, "k_g"): mlp(1.0)}, sm.digest())
    sm2 = attach_file(sm, tmp_path / "l.safetensors", live)
    out = sm2.apply(src, dtype=torch.bfloat16)
    for s in base:
        for i, (a, b) in enumerate(zip(base[s], out[s], strict=True)):
            assert torch.equal(a, b) == ((i, s) != (1, "k_g"))
    assert sm2.layer(1, "k_g").mlp is not None and sm2.layer(1, "k_sw").mlp is None
    with pytest.raises(ValueError):
        attach_file(sm, tmp_path / "l.safetensors", "0" * 16)         # sha mismatch
    other = save_overlay(tmp_path / "o.safetensors", {(1, "k_g"): mlp(1.0)}, "0" * 16)
    with pytest.raises(ValueError):
        attach_file(sm, tmp_path / "o.safetensors", other)            # base digest mismatch


R6_GAINS = ((5, 1.265), (11, 1.307), (17, 1.276), (23, 1.313), (29, 1.338), (35, 1.468), (41, 1.372), (47, 1.668),
            (53, 1.541), (59, 1.783))
R5G_SHA = "71ede71e79751c4a"


def test_gemma_r6_per_layer_gain_keys() -> None:
    """fixmaps-gemma round 6: per-layer gains (``ArmId.map_gain_layers``) on the R5g overlay arm. All ten earlier
    Gemma keys stay identical; the new arm keys apart from both the overlay arm and every scalar gain arm."""
    from kvt.maps.overlay import overlay_label

    ctx = config_context((GEMMA,), ("sup1k_tad_nu4_p128_tok",))
    spec, pair = ctx.evals.evals["docmath@on"], ctx.pairs[GEMMA]
    base = ArmId(kind="mapped", label="map:sup1k_tad_nu4_p128_tok", model=pair.receiver, backend=BackendId(kind="hf"),
                 source=pair.source, pair=GEMMA, map_digest="c9fc4926a5bb48a8", map_dtype=spec.map_dtype,
                 map_run_key="b8437603d47f1de5")
    kw = dict(spec=spec, bench_version=bench(spec.bench).version, items="eval",
              sampling=ctx.models[pair.receiver].sampling, rules=ctx.rules)

    def key(a: ArmId) -> str:
        return result_key(arm=arm_fields(a, ctx.models), **kw)

    nat = replace(base, label=oracle_label(base.label, ("k_g",)), native_slots=("k_g",))
    old = {
        "1990f8c611b643f6": base,
        "dcfba7d3da504962": nat,
        "04eb2d80c142d20a": replace(nat, native_mix=0.5),
        "0e1afe08efa9e6bf": replace(nat, native_mix=0.75),
        "7c7eed8b750b3eca": replace(nat, native_op="dir"),
        "fa11df575b5609d4": replace(nat, native_op="scale", native_tau=1.5),
        "f20d8c068185c1c5": replace(base, map_gain=1.25, map_gain_slots=("k_g",)),
        "32727446ee0f66c7": replace(base, map_gain=1.5, map_gain_slots=("k_g",)),
        "1951648356063d80": replace(base, map_gain=2.0, map_gain_slots=("k_g",)),
        "7d25357d61425991": replace(base, label=overlay_label(base.label, R5G_SHA), map_overlay=R5G_SHA,
                                    map_overlay_path="/root/kvt/overlays/gemma-4-e4b__gemma-4-31b/"
                                                     "kgmlp_generic.safetensors"),
    }
    for want, arm in old.items():
        assert key(arm) == want, arm.label
    ovl = old["7d25357d61425991"]
    lab = gain_layers_label(ovl.label, ("k_g",), R6_GAINS)
    arm = replace(ovl, label=lab, map_gain_slots=("k_g",), map_gain_layers=R6_GAINS)
    k = key(arm)
    assert k not in old
    assert lab.startswith("map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xL") and arm.entry == "sup1k_tad_nu4_p128_tok"
    fields = arm_fields(arm, ctx.models)
    assert fields["map_gain_layers"] == [[a, round(b, 4)] for a, b in R6_GAINS] and "map_gain" not in fields
    # gains are keyed rounded to 4 decimals; a different gain set keys apart
    assert key(replace(arm, map_gain_layers=tuple((a, b + 1e-6) for a, b in R6_GAINS))) == k
    assert key(replace(arm, map_gain_layers=tuple((a, b + 0.01) for a, b in R6_GAINS))) != k
    with pytest.raises(ValueError):
        replace(arm, map_gain=1.25)                                  # one convention: per-layer with map_gain unset
    with pytest.raises(ValueError):
        replace(arm, map_gain_layers=((5, 0.0),))
    with pytest.raises(ValueError):
        replace(arm, map_gain_slots=None)
    with pytest.raises(ValueError):
        replace(arm, map_gain_layers=tuple(reversed(R6_GAINS)))       # sorted


def test_job_gain_layers_checks() -> None:
    from kvt.config.schema import JobConfig

    kw = dict(pair="p", evals=("docmath",), think=("on",), arms=("map:m",))
    g = {"5": 1.2, "11": 1.3}
    JobConfig(**kw, map_overlay="/x.safetensors", map_gain_slots=("k_g",), map_gain_layers=g)
    for bad in (dict(map_gain_layers=g),                                           # no slots
                dict(map_gain_slots=("k_g",), map_gain_layers={"5": 0.0}),
                dict(map_gain_slots=("k_g",), map_gain_layers={"x": 1.2}),
                dict(map_gain=1.5, map_gain_slots=("k_g",), map_gain_layers=g),     # scalar must stay 1.0
                dict(map_gain_slots=("k_g",), map_gain_layers=g, oracle_native=("k_g",))):
        with pytest.raises(Exception):
            JobConfig(**kw, **bad)


def test_per_layer_gain_scales_named_layers_only() -> None:
    """Per-layer gains scale only the named layers of the named slot; head rows swapped in after stay native."""
    from types import SimpleNamespace

    import torch

    from kvt.maps.bridge import HeadRows, _apply_gain, _put_head

    g = torch.Generator().manual_seed(2)
    kg = [torch.randn(1, 6, 8, generator=g).to(torch.bfloat16) for _ in range(3)]
    ksw = [torch.randn(1, 6, 8, generator=g).to(torch.bfloat16) for _ in range(3)]
    head = {s: [torch.randn(1, 2, 8, generator=g).to(torch.bfloat16) for _ in range(3)] for s in ("k_g", "k_sw")}
    rec = SimpleNamespace(cache=SimpleNamespace(slots=[SimpleNamespace(name="k_g", layers=(0, 1, 2)),
                                                       SimpleNamespace(name="k_sw", layers=(0, 1, 2))]))
    box = {"k_g": list(kg), "k_sw": list(ksw)}
    _apply_gain(box, rec, None, ("k_g",), ((0, 1.5), (2, 0.75)))
    _put_head(box, [HeadRows(slots=head, length=2)], torch.arange(6))
    assert torch.equal(box["k_g"][0][:, 2:], (kg[0][:, 2:].float() * 1.5).to(torch.bfloat16))
    assert torch.equal(box["k_g"][1][:, 2:], kg[1][:, 2:])                         # unlisted layer: unscaled
    assert torch.equal(box["k_g"][2][:, 2:], (kg[2][:, 2:].float() * 0.75).to(torch.bfloat16))
    for i in range(3):
        assert torch.equal(box["k_g"][i][:, :2], head["k_g"][i])                  # head rows native, unscaled
        assert torch.equal(box["k_sw"][i][:, 2:], ksw[i][:, 2:])                  # other slot untouched
    with pytest.raises(ValueError):
        _apply_gain({"k_g": list(kg)}, rec, None, ("k_g",), ((7, 1.5),))          # not a k_g layer


def test_overlay_then_gain_composes(tmp_path) -> None:
    """Overlay plus per-layer gain = g * (W0 x + MLP(x)) on the gained layer, the overlay alone elsewhere."""
    from types import SimpleNamespace

    import torch

    from kvt.maps.artifact import MlpResidual
    from kvt.maps.bridge import _apply_gain
    from kvt.maps.overlay import attach_file, save_overlay

    sm = _toy_map()
    g = torch.Generator().manual_seed(5)
    src = {"k": [torch.randn(1, 5, 6, generator=g), torch.randn(1, 5, 6, generator=g)],
           "v": [torch.randn(1, 5, 6, generator=g), torch.randn(1, 5, 6, generator=g)]}
    def mlp() -> MlpResidual:
        return MlpResidual(up=torch.randn(12, 16, generator=g), b1=torch.randn(16, generator=g),
                           down=torch.randn(16, 8, generator=g), activation="gelu_erf")

    sha = save_overlay(tmp_path / "l.safetensors", {(1, "k_g"): mlp(), (2, "k_g"): mlp()}, sm.digest())
    ov = attach_file(sm, tmp_path / "l.safetensors", sha).apply(src, dtype=torch.bfloat16)
    base = sm.apply(src, dtype=torch.bfloat16)
    rec = SimpleNamespace(cache=SimpleNamespace(slots=[SimpleNamespace(name="k_g", layers=(0, 1, 2)),
                                                       SimpleNamespace(name="k_sw", layers=(0, 1, 2))]))
    box = {k: list(v) for k, v in ov.items()}
    _apply_gain(box, rec, None, ("k_g",), ((1, 1.3),))
    assert not torch.equal(ov["k_g"][1], base["k_g"][1])                          # the overlay acts on layer 1
    assert torch.equal(box["k_g"][1], (ov["k_g"][1].float() * 1.3).to(torch.bfloat16))   # g * (W0 x + MLP(x))
    assert torch.equal(box["k_g"][2], ov["k_g"][2]) and torch.equal(box["k_g"][0], base["k_g"][0])
    for a, b in zip(box["k_sw"], ov["k_sw"], strict=True):
        assert torch.equal(a, b)
