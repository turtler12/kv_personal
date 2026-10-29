"""``ArmId.native_slots`` (``JobConfig.oracle_native``) keys: the improve rounds' oracle arms on
``map:sup1k_s1_tok`` (map digest 238e90980ecc054f) for gsminf@on. Unset keeps the plain map's key (f736244ba34240e3);
``("k", "v")`` keeps round 1's natkv key (5466acbe3e36d7f6); ``("k",)`` and ``("v",)`` (round 3) get keys of their own."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId, gain_label, oracle_label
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
