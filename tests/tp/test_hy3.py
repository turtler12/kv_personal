"""Hy3 tensor parallelism on the CPU (gloo, spawned ranks; tiny fp32 ``hy_v3`` and ``hy_v3_sparse``, top-2 of 4:
the router bias on the block picks experts, foreign ones take the EP sentinel), saved in the real checkpoint layout
(per-expert tensors, ``router.gate``, ``expert_bias``, ``shared_mlp``): ``GqaAdapter`` on ``tp_placement()`` (heads,
MLP widths, whole experts streamed per rank by ``kvt.dist.mla.load_sharded`` with the family's renames) vs TP1, at 1e-5:
logits, each rank's KV-head slots, o_proj inputs, attention mass, 16 greedy decode steps, slot gradients."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn

THREADS = 4
T, CONT, N_DEC = 24, 6, 16
TOL = 1e-5


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_hy3")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_hy3")
    for name in ("hy_v3", "hy_v3_sparse"):
        build(name, root)
    return root


def _run(rank: int, root: str, name: str) -> dict:
    """One rank (or TP1 at world 1): load, then logits / slots / probes / decode / slot gradients."""
    from kvt.dist import tp
    from kvt.dist.moe import is_moe
    from kvt.dist.shard import tp_placement
    from kvt.models.gqa import GqaAdapter, load_text_model
    from tests.fixtures.tiny_models import build

    torch.manual_seed(0)
    fx = build(name, Path(root))
    model, dmap = load_text_model(fx.spec, tp_placement(), dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, tp_placement(), train=True)
    assert (a.tp is not None) == (tp.world > 1)
    moe = [layer.mlp for layer in a.model.model.layers if is_moe(layer.mlp)]
    out: dict = {"local_heads": a.n_heads, "local_experts": int(moe[0].experts.num_experts)}
    ids = fx.ids(T + CONT, seed=3)
    with torch.no_grad():
        pre = a.forward(ids[None, :T], a.new_cache(), position_ids=torch.arange(T)[None], logits_to_keep=0)
        out["logits"] = pre.logits[0].float().clone()
        slots = a.to_slots(pre.cache)
        out["slots"] = {s: [t.clone() for t in per] for s, per in slots.items()}
        out["o_in"] = torch.stack(a.o_proj_inputs(ids[None, :T], a.new_cache(), [0, 2]))
        out["mass"] = a.attention_mass(ids[None, :T], query_every=3, min_gap=2, sinks=1, stride=2, query_block=4)
        ds = a.new_decode_state(2, T + N_DEC + 2)
        firsts = []
        for s, (lo, hi) in enumerate(((0, T), (4, T - 3))):
            p = a.prefill(ids[None, lo:hi])
            ds.insert(s, p.cache, hi - lo)
            firsts.append(int(p.logits[0, -1].argmax()))
        tok = torch.tensor(firsts)
        steps, toks = [], [tok.clone()]
        for _ in range(N_DEC):
            lg = ds.step(tok, torch.tensor([True, True]))
            steps.append(lg.float().clone())
            tok = lg.argmax(-1)
            toks.append(tok.clone())
    out["dec_logits"], out["dec_tokens"] = torch.stack(steps), torch.stack(toks)
    leaf = {s: [t.detach().clone().requires_grad_() for t in per] for s, per in slots.items()}
    cache = a.from_slots(leaf, positions=torch.arange(T)[None], dtype=a.dtype, frozen=True)
    logits = a.forward(ids[None, T:], cache, position_ids=torch.arange(T, T + CONT)[None], logits_to_keep=0).logits
    w = torch.randn(logits.shape, generator=torch.Generator().manual_seed(5))
    (logits.float() * w).sum().backward()
    out["grads"] = {s: [t.grad.clone() for t in leaf[s]] for s in ("k", "v")}
    out["loss_logits"] = logits.detach().float().clone()
    return out


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float(), ref.detach().float()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


def _rank_check(rank: int, root: str, name: str, ref_path: str) -> dict:
    """One rank: :func:`_run`, then its errors against TP1's (``ref_path``); slots / gradients on this rank's KV-head
    columns (gradients of a replicated head summed over its ranks: collective)."""
    import hashlib

    from kvt.dist import tp
    from kvt.dist.shard import kv_slice

    got, ref = _run(rank, root, name), torch.load(ref_path)
    n_kv, hd = 2, 16
    cols = kv_slice(n_kv, tp.world, rank)
    cols = slice(cols.start * hd, cols.stop * hd)
    err = {key: _rel(got[key], ref[key]) for key in ("logits", "o_in", "mass", "dec_logits", "loss_logits")}
    err["slots"] = max(_rel(g, r[..., cols]) for s, per in ref["slots"].items()
                       for g, r in zip(got["slots"][s], per, strict=True))
    err["grads"] = 0.0
    for s in ("k", "v"):
        for g, r in zip(got["grads"][s], ref["grads"][s], strict=True):
            full = torch.zeros_like(r)
            full[..., cols] = g
            err["grads"] = max(err["grads"], _rel(tp.all_reduce(full.contiguous()), r))
    digest = hashlib.sha256(got["logits"].numpy().tobytes() + got["dec_logits"].numpy().tobytes()).hexdigest()
    return {"err": err, "tokens_equal": bool(torch.equal(got["dec_tokens"], ref["dec_tokens"])), "digest": digest,
            "heads": int(got["local_heads"]), "ref_heads": int(ref["local_heads"]),
            "experts": int(got["local_experts"]), "ref_experts": int(ref["local_experts"])}


@pytest.mark.parametrize(("name", "world"), [("hy_v3", 2), ("hy_v3", 4), ("hy_v3_sparse", 2), ("hy_v3_sparse", 4)])
def test_hy3_tp_equals_tp1(tiny_root: Path, tmp_path: Path, name: str, world: int) -> None:
    ref_path = tmp_path / "ref.pt"
    torch.save(_run(0, str(tiny_root), name), ref_path)
    got = spawn(_rank_check, world, "gloo", str(tiny_root), name, str(ref_path), threads=THREADS)
    for rank, g in enumerate(got):
        assert g["heads"] * world == g["ref_heads"] and g["experts"] * world == g["ref_experts"], (rank, g)
        assert g["tokens_equal"], (rank, g)
        bad = {k: v for k, v in g["err"].items() if v > TOL}
        assert not bad, (rank, g["err"])
        assert g["digest"] == got[0]["digest"], rank          # every rank: bitwise the same logits
