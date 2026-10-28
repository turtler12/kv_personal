"""DeepSeek-V4 tensor parallelism on the CPU (gloo, spawned ranks, tiny V4-Pro with SPARSE indexer selection and
top-2-of-4 hash / top-k routing, so the index-score all-reduce and the expert-parallel sentinel path are live):
``Dsv4Adapter`` on ``tp_placement()`` (query heads, output groups, indexer heads, experts and shared-expert columns
streamed per rank, ``kvt.dist.dsv4``; CSA blocks masked or, forced, gathered) vs the unsharded TP1 load, in fp32 at
3e-5: every position's logits, the slots (replicated), the grouped o-projection inputs (gathered heads), and the
slot gradients through a frozen ``from_slots`` prefix (their SUM over ranks is TP1's). Then the same model stored as
the real checkpoints are (DeepSeek key names, FP8 e4m3 16x16 blocks, packed FP4 experts, ue8m0 scales): each rank's
streamed shard, dequantised, gives TP1's logits of the dequantised checkpoint (transformers' own load of the DeepSeek
names)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn

THREADS = 4
T, CONT = 26, 6
TOL = 3e-5
NAME = "dsv4_pro_sparse"


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_dsv4")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build
    from tests.models_dsv4.quant import write_quantized

    root = tmp_path_factory.mktemp("tiny_tp_dsv4")
    fx = build(NAME, root)
    write_quantized(fx.path, root / "fp8", dequantized=False)
    write_quantized(fx.path, root / "deq", dequantized=True)
    return root


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float(), ref.detach().float()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------- bf16 adapter
def _run(rank: int, root: str, sparse: bool | None = None) -> dict:
    """One rank (TP1 at world 1): load, then logits / slots / o-projection inputs / slot gradients (``sparse``: the
    attention's compressed path, ``dsv4_attn.FORCE_SPARSE``)."""
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.models import dsv4_attn
    from kvt.models.dsv4 import Dsv4Adapter
    from tests.fixtures.tiny_models import build

    dsv4_attn.FORCE_SPARSE = sparse
    torch.manual_seed(0)
    fx = build(NAME, Path(root))
    a = Dsv4Adapter.load(fx.spec, tp_placement(), train=True)
    assert (a.tp is not None) == (tp.world > 1)
    a.model.float()
    out: dict = {"local_heads": a.model.model.layers[0].self_attn.num_heads,
                 "experts": a.model.model.layers[0].mlp.experts.num_experts}
    ids = torch.tensor([[*fx.start_ids, *fx.ids(T + CONT - len(fx.start_ids), seed=3).tolist()]])
    with torch.no_grad():
        pre = a.prefill(ids[:, :T], logits_to_keep=0)
        out["logits"] = pre.logits[0].float().clone()
        slots = a.to_slots(pre.cache)
        out["slots"] = {s: [None if t is None else t.clone() for t in per] for s, per in slots.items()}
        out["o_in"] = torch.stack(a.o_proj_inputs(ids[:, :T], a.new_cache(), [0, 2]))
    trainable = {s.name for s in a.cache.slots if s.trainable}
    leaf = {s: [None if t is None else t.detach().clone().requires_grad_(s in trainable) for t in per]
            for s, per in slots.items()}
    cache = a.from_slots(leaf, positions=torch.arange(T), dtype=a.dtype, frozen=True)
    logits = a.forward(ids[:, T:], cache, position_ids=torch.arange(T, T + CONT)[None], logits_to_keep=0).logits
    w = torch.randn(logits.shape, generator=torch.Generator().manual_seed(5))
    (logits.float() * w).sum().backward()
    out["grads"] = {s: [None if t is None or t.grad is None else t.grad.clone() for t in leaf[s]] for s in trainable}
    out["loss_logits"] = logits.detach().float().clone()
    return out


def _rank_check(rank: int, root: str, ref_path: str, sparse: bool | None = None) -> dict:
    """One rank: :func:`_run`, then its errors against TP1's (``ref_path``); slot gradients summed over the ranks."""
    import hashlib

    from kvt.dist import tp

    got, ref = _run(rank, root, sparse), torch.load(ref_path)
    err = {k: _rel(got[k], ref[k]) for k in ("logits", "o_in", "loss_logits")}
    err["slots"] = max(_rel(g, r) for s, per in ref["slots"].items() for g, r in zip(got["slots"][s], per, strict=True)
                       if r is not None and r.numel())
    err["grads"] = err["partial"] = 0.0
    for s, per in ref["grads"].items():
        for g, r in zip(got["grads"][s], per, strict=True):
            if r is None or not r.abs().max() > 0:
                continue
            err["partial"] = max(err["partial"], _rel(g, r))                   # this rank's heads alone
            err["grads"] = max(err["grads"], _rel(tp.all_reduce(g.contiguous()), r))
    digest = hashlib.sha256(got["logits"].numpy().tobytes() + got["loss_logits"].numpy().tobytes()).hexdigest()
    return {"err": err, "digest": digest, "heads": int(got["local_heads"]), "ref_heads": int(ref["local_heads"]),
            "experts": int(got["experts"]), "ref_experts": int(ref["experts"])}


@pytest.mark.parametrize("sparse", [None, True])
def test_dsv4_tp_equals_tp1(tiny_root: Path, tmp_path: Path, sparse: bool | None) -> None:
    from kvt.models import dsv4_attn

    ref_path = tmp_path / "ref.pt"
    try:
        ref = _run(0, str(tiny_root), sparse)
    finally:
        dsv4_attn.FORCE_SPARSE = None
    assert any(float(t.abs().max()) > 0 for per in ref["grads"].values() for t in per if t is not None)
    torch.save(ref, ref_path)
    world = 2
    got = spawn(_rank_check, world, "gloo", str(tiny_root), str(ref_path), sparse, threads=THREADS)
    for rank, g in enumerate(got):
        assert g["heads"] * world == g["ref_heads"] and g["experts"] * world == g["ref_experts"], (rank, g)
        bad = {k: v for k, v in g["err"].items() if k != "partial" and v > TOL}
        assert not bad, (rank, g["err"])
        assert g["err"]["partial"] > 1e-3, (rank, g["err"])    # one rank's slot gradient is a partial sum
        assert g["digest"] == got[0]["digest"], rank          # every rank: bitwise the same logits


# ------------------------------------------------------------------------------------------------- FP8 / FP4 load
def _quant_spec(root: Path, sub: str):  # noqa: ANN202 - a ModelSpec
    from tests.fixtures.tiny_models import build

    spec = build(NAME, root).spec
    fp8 = sub == "fp8"
    return dataclasses.replace(spec, name=f"{spec.name}-{sub}", hf_id=str(root / sub), tokenizer_id=str(root / sub),
                               weights="fp8_native" if fp8 else "bf16", fp8_bwd_dtype="bf16" if fp8 else None)


def _ids(root: Path) -> torch.Tensor:
    from tests.fixtures.tiny_models import build

    fx = build(NAME, root)
    return torch.tensor([[*fx.start_ids, *fx.ids(T - len(fx.start_ids), seed=4).tolist()]])


def _quant_rank(rank: int, root: str) -> dict:
    """One rank: the streamed FP8 / FP4 shard (dtypes and local shapes as stored), dequantised in place -> logits."""
    from kvt.dist import tp
    from kvt.dist.dsv4 import load_sharded
    from kvt.models import registry
    from tests.models_dsv4.quant import dequantize_

    spec = _quant_spec(Path(root), "fp8")
    model = load_sharded(spec, registry.hf_config(spec), device="cpu")
    ex = model.model.layers[2].mlp.experts
    attn = model.model.layers[2].self_attn
    stored = {"experts": (str(ex.gate_up_proj.dtype), tuple(ex.gate_up_proj.shape),
                          str(ex.gate_up_proj_scale_inv.dtype)),
              "q_b": (str(attn.q_b_proj.weight.dtype), tuple(attn.q_b_proj.weight.shape),
                      tuple(attn.q_b_proj.weight_scale_inv.shape)),
              "o_a": tuple(attn.o_a_proj.weight.shape), "world": tp.world}
    dequantize_(model)
    with torch.no_grad():
        logits = model(input_ids=_ids(Path(root)), use_cache=False, logits_to_keep=0).logits[0]
    return {"stored": stored, "logits": logits.float()}


def test_quantised_checkpoint_streams_per_rank(tiny_root: Path) -> None:
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(str(tiny_root / "deq"), dtype=torch.float32,
                                               attn_implementation="eager").eval()
    with torch.no_grad():
        want = ref(input_ids=_ids(tiny_root), use_cache=False, logits_to_keep=0).logits[0].float()
    got = spawn(_quant_rank, 2, "gloo", str(tiny_root), threads=THREADS)
    for rank, g in enumerate(got):
        dt, shape, sdt = g["stored"]["experts"]
        assert dt == "torch.int8" and shape == (2, 64, 48) and sdt == "torch.float8_e8m0fnu", g["stored"]
        assert g["stored"]["q_b"] == ("torch.float8_e4m3fn", (64, 24), (4, 2)), g["stored"]
        assert g["stored"]["o_a"] == (16, 64) and g["stored"]["world"] == 2
        assert _rel(g["logits"], want) <= TOL, (rank, _rel(g["logits"], want))
