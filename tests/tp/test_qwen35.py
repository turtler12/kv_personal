"""Tensor-parallel Qwen3.5 (Gated DeltaNet + gated full attention; ``kvt/dist/shard_deltanet.py``) against the
unsharded model.

CPU (gloo, spawned ranks; tiny random Qwen3.5 checkpoints in fp32, the torch reference delta-rule kernels): each rank
loads the whole model (TP1) and its head shard through ``load_text_model`` and compares, to 1e-5 relative,

* the logits of a 40-token prefill;
* the slots: each rank's local columns of every head-sharded slot (``k`` / ``v`` by KV head, ``q_pre`` / ``k_pre`` by
  DeltaNet key head, ``v_pre`` / ``a`` / ``b`` by value head) and, all-gathered (``shard_deltanet.gather_slots``),
  the whole model's; the replicated feature ``h`` whole on every rank;
* a 16-token greedy decode on ``Qwen35DecodeState`` (two rows filled at different lengths, a third inserted from a
  ``from_slots`` prefix and extended), teacher-forced on TP1's tokens: every step's logits (to ``DECODE_TOL`` = 5e-5:
  the recurrent state S carries the rounding of every step forward; 1.1e-5 measured at TP 4) and identical argmax
  tokens;
* generation through ``PaddedEngine`` (the eval path): greedy and sampled rows, a shared document prefix, a
  stop id and a follow-up request; identical tokens to the TP1 engine on every rank (one control flow);
* the slot gradients through a frozen prefix (the stage-2 student pattern): local grads equal TP1's columns (summed
  over the ranks holding a replicated KV / key head) to ``GRAD_TOL`` = 2e-4 of the layer's largest grad. The backward through the chunked gated
  delta rule amplifies fp32 rounding: scaling TP1's row-parallel weights by (1 + 1e-7 noise), the size of the
  summation-order change TP makes, moves these grads by up to 2.8e-4 relative (measured 2026-10-22; TP itself: <= 4e-5
  at TP 2); a wrong head cut moves them by O(1).

TP 2 on 2 key / 4 value heads (the 4B's head repeat) and on 4 / 4 (the 0.8B's), TP 4 replicating the attention KV
heads and the DeltaNet key heads. A world the heads do not split over is refused (a plan error).

GPU (``KVT_TP_GPU=1``, >= 2 CUDA devices and the pinned checkpoints in /dev/shm; NCCL ranks, bf16): TP 2 / TP 4 vs
TP 1 on the real 4B (and the 0.8B at TP 4: its 2 attention KV heads replicated): mean KL(TP1 || TPn) of a natural-text prefill, 32 greedy tokens of the decode state and the slot grads
through a frozen bf16 prefix (stage-2 smoke, the gated delta rule's agreed kernel). Prints
``Q35-TP {json}`` lines (run with ``-s``). Measured 2026-10-22 on 4x H200: KL 6.9e-4 (TP 2) / 5.5e-4 (TP 4), 32 / 32
greedy tokens equal at TP 2, at TP 4 a split at token 20 on an exact top-2 tie (gap 0.0); worst per-layer grad cosine
vs TP1 0.997 (TP 2) / 0.961 (TP 4: ``q_pre``, whose prefix grads reach only the 3 conv-state columns; against an fp32
TP1 truth bf16 TP1 is at 0.9975 and TP 4 at 0.978 there, every other slot >= 0.99).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.dist.launch import spawn

TOL = 1e-5
GRAD_TOL = 2e-4     # slot gradients (module doc: the fp32 noise floor of the delta-rule backward)
DECODE_TOL = 5e-5   # 16 decode steps (module doc: rounding carried by the recurrent state)
THREADS = 4
CONFIGS = {
    "rep2": {"linear_num_key_heads": 2, "linear_num_value_heads": 4},   # Qwen3.5-4B: 16 key / 32 value heads
    "rep1": {"linear_num_key_heads": 4, "linear_num_value_heads": 4},   # Qwen3.5-0.8B: 16 / 16
}
ROPE = {"k": "half", "v": "none", "q_pre": "none", "k_pre": "none", "v_pre": "none", "a": "none", "b": "none",
        "h": "none"}


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (inherited by the spawned ranks)."""
    base = tmp_path_factory.mktemp("kvt_roots_tp_q35")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny checkpoints, written once here so the ranks only read them."""
    root = tmp_path_factory.mktemp("tiny_tp_q35")
    for name in CONFIGS:
        _build(root, name)
    return root


# ------------------------------------------------------------------------------------------------- tiny checkpoints
def _config(name: str):  # noqa: ANN202
    from transformers import Qwen3_5TextConfig

    from tests.fixtures.tiny_models import VOCAB

    blocks = 2
    return Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=4 * blocks,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * blocks,
        max_position_embeddings=256, initializer_range=0.1, tie_word_embeddings=True, pad_token_id=0,
        eos_token_id=2, bos_token_id=None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 2], "mrope_interleaved": True},
        **CONFIGS[name])


def _spec(root: Path, name: str):  # noqa: ANN202
    from kvt.config.schema import ModelSpec
    from tests.fakes.fake_adapter import QWEN3_SAMPLING

    cfg = _config(name)
    path = root / name
    geometry = {"layers": cfg.num_hidden_layers, "attention_layers": cfg.num_hidden_layers // 4,
                "kv_heads": cfg.num_key_value_heads, "head_dim": cfg.head_dim,
                "linear_k_heads": cfg.linear_num_key_heads, "linear_v_heads": cfg.linear_num_value_heads,
                "linear_k_dim": cfg.linear_key_head_dim, "linear_v_dim": cfg.linear_value_head_dim}
    return ModelSpec(
        name=f"tiny-q35-{name}", hf_id=str(path), revision="0" * 40, adapter="qwen3_5", adapter_options={},
        tokenizer_id=str(path), tokenizer_revision="0" * 40, chat="qwen3_5", chat_options={}, thinking="toggle",
        seq_prefix=(), weights="bf16", fp8_bwd_dtype=None, rope=ROPE, geometry=geometry, context_max=256,
        hf_cache="shm", sampling=QWEN3_SAMPLING, weight_gb=0.01, prefill_chunk=None)


def _build(root: Path, name: str) -> None:
    from types import SimpleNamespace

    from transformers import Qwen3_5ForCausalLM

    from tests.fixtures.tiny_models import _write_tokenizer

    path = root / name
    if (path / "config.json").exists():
        return
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = Qwen3_5ForCausalLM(_config(name))
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    _write_tokenizer(SimpleNamespace(specials=("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"),
                                     pad=0, eos=(2,), bos=None), path)


def _rel(got: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor | None = None) -> float:
    """max |got - ref| / max |scale| (default ``ref``)."""
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    scale = ref if scale is None else scale.detach().float().cpu()
    return float((got - ref).abs().max() / scale.abs().max().clamp_min(1e-12))


def _ids(n: int, seed: int) -> torch.Tensor:
    from tests.fixtures.tiny_models import N_SPECIAL, VOCAB

    return torch.randint(N_SPECIAL, VOCAB, (n,), generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------------------------------- rank workers
def _adapters(root: Path, name: str, device: str = "cpu", dtype: torch.dtype = torch.float32):  # noqa: ANN202
    """(TP1 whole model on ``device``, this rank's shard) of tiny config ``name`` (or a real spec)."""
    from kvt.dist.shard import tp_placement
    from kvt.models.base import Placement
    from kvt.models.qwen3_5 import Qwen35Adapter, load_text_model

    spec = _spec(root, name)
    out = []
    for place in (Placement(devices=(device,)), tp_placement()):
        model, dmap = load_text_model(spec, place, dtype=dtype)
        out.append(Qwen35Adapter.from_model(spec, model, dmap, place))
    return out[0], out[1]


def _cols(plan, name: str, head_dim: int) -> slice | None:  # noqa: ANN001
    from kvt.dist.shard_deltanet import slot_plan

    sub = slot_plan(plan, name)
    return None if sub is None else slice(sub.kv.start * head_dim, sub.kv.stop * head_dim)


def _model(rank: int, root: str, name: str) -> dict[str, float]:
    """One rank: every comparison of the module doc; returns {what: relative error} (``tok`` entries: 0 = equal)."""
    from kvt.dist import tp
    from kvt.dist.shard import kv_slice
    from kvt.dist.shard_deltanet import gather_slots, slot_plan
    from kvt.models import gated_delta

    with gated_delta.kernel("reference"):
        ref, sh = _adapters(Path(root), name)
        plan = sh.tp
        assert plan is not None and ref.tp is None and sh.n_kv == max(1, ref.n_kv // tp.world)
        whole = {s.name: s for s in ref.cache.slots}
        for s in sh.cache.slots:
            cols = _cols(plan, s.name, s.head_dim)
            assert s.width == (whole[s.name].width if cols is None else cols.stop - cols.start), s
        errs: dict[str, float] = {}
        total, prefix = 40, 24
        ids = _ids(total, 3)[None]
        pos = torch.arange(total)[None]
        r = ref.forward(ids, ref.new_cache(1), position_ids=pos, logits_to_keep=0)
        s = sh.forward(ids, sh.new_cache(1), position_ids=pos, logits_to_keep=0)
        errs["logits"] = _rel(s.logits, r.logits)
        rs, ss = ref.to_slots(r.cache), sh.to_slots(s.cache)
        gs = gather_slots(ss, plan)
        for k, per in rs.items():
            for layer, a in enumerate(per):
                if a is None:
                    assert ss[k][layer] is None
                    continue
                cols = _cols(plan, k, whole[k].head_dim)
                errs[f"slot {k}{layer}"] = _rel(ss[k][layer], a if cols is None else a[..., cols], a)
                errs[f"gathered {k}{layer}"] = _rel(gs[k][layer], a)
        errs.update(_decode(ref, sh, plan))
        # gradients through a frozen prefix: local slot grads == TP1's columns (summed over the ranks holding a
        # replicated head)
        with torch.no_grad():
            pre = ref.to_slots(ref.forward(ids[:, :prefix], ref.new_cache(1), position_ids=pos[:, :prefix]).cache)
        mapped = [x.name for x in ref.cache.slots if x.mapped]
        grads = []
        for a, mine in ((ref, False), (sh, True)):
            a.train_mode = True
            leaf = {}
            for k in mapped:
                cols = _cols(plan, k, whole[k].head_dim) if mine else None
                leaf[k] = [None if t is None else (t if cols is None else t[..., cols]).detach().clone()
                           .requires_grad_() for t in pre[k]]
            cache = a.from_slots(leaf, positions=pos[0, :prefix], dtype=torch.float32, frozen=True)
            out = a.forward(ids[:, prefix:], cache, position_ids=pos[:, prefix:], logits_to_keep=0)
            w = torch.linspace(0.5, 1.5, out.logits.shape[1])[None, :, None]
            (out.logits.float().log_softmax(-1)[..., :8] * w).sum().backward()
            grads.append(leaf)
        for k in mapped:
            sub = slot_plan(plan, k)
            cols = _cols(plan, k, whole[k].head_dim)
            owners = torch.tensor([kv_slice(sub.n_kv, tp.world, q).start for q in range(tp.world)])
            for layer, (a, b) in enumerate(zip(grads[0][k], grads[1][k], strict=True)):
                if a is None:
                    continue
                every = tp.all_gather(b.grad[None], dim=0)                 # [world, B, T, local width]
                summed = every[owners == sub.kv.start].sum(0) if tp.world > sub.n_kv else b.grad
                errs[f"grad {k}{layer}"] = _rel(summed, a.grad[..., cols], a.grad)   # scale: the whole layer's
    return errs


def _decode(ref, sh, plan) -> dict[str, float]:  # noqa: ANN001
    """16 greedy steps on both decode states (module doc), teacher-forced on TP1's tokens."""
    from kvt.dist.shard_deltanet import slot_plan

    errs: dict[str, float] = {}
    states = [a.new_decode_state(4, 64) for a in (ref, sh)]
    prompts = [_ids(9, 11), _ids(13, 12)]
    got = [st.fill([0, 1], prompts) for st in states]
    errs["decode fill"] = _rel(got[1], got[0])
    pre_ids = _ids(12, 13)
    pos = torch.arange(12)
    with torch.no_grad():
        whole = ref.to_slots(ref.forward(pre_ids[None], ref.new_cache(1), position_ids=pos[None]).cache)
    for st, a, mine in ((states[0], ref, False), (states[1], sh, True)):
        slots = {}
        for s in ref.cache.slots:
            if not s.mapped:
                continue
            sub = slot_plan(plan, s.name) if mine else None
            cols = None if sub is None else slice(sub.kv.start * s.head_dim, sub.kv.stop * s.head_dim)
            slots[s.name] = [None if t is None else t if cols is None else t[..., cols] for t in whole[s.name]]
        st.insert(2, a.from_slots(slots, positions=pos, dtype=a.dtype, frozen=False), 12)
    tail = [st.extend(2, _ids(5, 14)) for st in states]
    errs["decode insert+extend"] = _rel(tail[1], tail[0])
    last = torch.cat([got[0], tail[0][None]])
    worst = 0.0
    for step in range(16):
        tok = last.argmax(-1)
        outs = [st.step(tok, torch.ones(3, dtype=torch.bool)) for st in states]
        worst = max(worst, _rel(outs[1], outs[0]))
        errs[f"tok {step}"] = float(not torch.equal(outs[1].argmax(-1), outs[0].argmax(-1)))
        last = outs[0]
    errs["decode steps"] = worst
    return errs


def _engine(rank: int, root: str) -> dict[str, dict[str, tuple[int, ...]]]:
    """Generation through ``PaddedEngine`` on TP1 and on this rank's shard (module doc): {"tp1" / "tp": {row: ids}}."""
    from kvt.config.schema import Sampling
    from kvt.engine.padded import PaddedEngine
    from kvt.evals.arms import NativePrefix
    from kvt.gen.base import GenRequest, GenResult
    from kvt.models import gated_delta

    sampled = Sampling(temperature=0.7, top_p=0.9, top_k=20)

    def req(rid: str, prompt: torch.Tensor, n: int, **kw: object) -> GenRequest:
        return GenRequest(row_id=rid, prompt_ids=tuple(int(t) for t in prompt), messages=None, thinking=False,
                          max_new=n, sampling=kw.get("sampling"), seed=int(kw.get("seed", 0)),   # type: ignore[arg-type]
                          stop_ids=kw.get("stop", frozenset()), prefix=kw.get("prefix"))       # type: ignore[arg-type]

    doc = _ids(25, 10)
    prefix = NativePrefix(key="doc", ids=tuple(int(t) for t in doc))
    reqs = [req(f"q{j}", torch.cat([doc, _ids(k, 20 + j)]), 12, prefix=prefix, sampling=sampled if j else None,
                seed=j) for j, k in enumerate((4, 6, 6))]
    reqs += [req(f"p{j}", _ids(k, 30 + j), 12, sampling=sampled if j % 2 else None, seed=5 + j,
                 stop=frozenset({17}) if j == 2 else frozenset()) for j, k in enumerate((7, 13, 21, 13))]
    retry = req("p0|retry", _ids(7, 30), 10, sampling=sampled, seed=7)
    out: dict[str, dict[str, tuple[int, ...]]] = {}
    with gated_delta.kernel("reference"):
        for tag, a in zip(("tp1", "tp"), _adapters(Path(root), "rep2"), strict=True):
            got: dict[str, tuple[int, ...]] = {}

            def sink(r: GenResult, got: dict = got) -> list[GenRequest]:
                got[r.row_id] = tuple(r.ids)
                return [retry] if r.row_id == "p0" else []

            PaddedEngine(a, loop=None, slots=3, cuda_graphs=False).generate(reqs, sink, done=frozenset())
            out[tag] = got
    return out


# ------------------------------------------------------------------------------------------------- CPU tests
def _check(results: list[dict[str, float]]) -> None:
    for rank, errs in enumerate(results):
        tol = {"grad": GRAD_TOL, "decode steps": DECODE_TOL}
        bad = {k: v for k, v in errs.items() if not v <= next((t for p, t in tol.items() if k.startswith(p)), TOL)}
        assert not bad, f"rank {rank}: {bad}"


@pytest.mark.parametrize("name", list(CONFIGS))
def test_tp2_equals_tp1(tiny_root: Path, name: str) -> None:
    _check(spawn(_model, 2, "gloo", str(tiny_root), name, threads=THREADS))


def test_tp2_engine_generate(tiny_root: Path) -> None:
    got = spawn(_engine, 2, "gloo", str(tiny_root), threads=THREADS)
    assert len(got[0]["tp1"]) == 8 and all(len(v) == 12 for k, v in got[0]["tp1"].items() if k not in ("p2", "p0|retry"))
    for rank, g in enumerate(got):
        assert g["tp"] == g["tp1"] == got[0]["tp1"], f"rank {rank}"


def test_tp4_replicates_heads(tiny_root: Path) -> None:
    """4 ranks on 2 attention KV heads and 2 DeltaNet key heads (4 value heads): each KV / key head on two ranks, one
    value head per rank; gradients of a shared head add up."""
    _check(spawn(_model, 4, "gloo", str(tiny_root), "rep2", threads=2))


def test_world_errors(tiny_root: Path) -> None:
    """A world the heads do not split over is refused with a plan error (no group needed); world 1 is untouched."""
    from transformers import Qwen3_5ForCausalLM

    from kvt.dist.shard_deltanet import hybrid_plan, shard_qwen35_model, world_error

    cfg = _config("rep2")
    assert world_error(cfg, 2) is None and world_error(cfg, 4) is None
    assert "cannot be split over 3" in str(world_error(cfg, 3)) and world_error(cfg, 8) is not None
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    with pytest.raises(ValueError, match="cannot be split"):
        hybrid_plan(model, 0, 3)
    assert shard_qwen35_model(model, rank=0, world=1) is None and not hasattr(model, "_kvt_tp")
    plan = shard_qwen35_model(model, rank=1, world=2)        # meta tensors shard too
    la = model.model.layers[0].linear_attn
    assert (la.num_k_heads, la.num_v_heads, la.conv_dim) == (1, 2, 2 * 16 + 2 * 16)
    assert tuple(la.in_proj_qkv.weight.shape) == (64, 64) and tuple(la.conv1d.weight.shape) == (64, 1, 4)
    assert (plan.k, plan.v, plan.kv, plan.q) == (slice(1, 2), slice(2, 4), slice(1, 2), slice(2, 4))
    assert tuple(model.model.layers[3].self_attn.q_proj.weight.shape) == (2 * 2 * 32, 64)


def test_world1_is_untouched(tiny_root: Path) -> None:
    """Outside a group ``tp_placement`` loads the whole model: no plan, the whole CacheSpec, identical logits."""
    from kvt.models import gated_delta

    with gated_delta.kernel("reference"):
        a, b = _adapters(tiny_root, "rep2")
    assert b.tp is None and a.cache == b.cache
    ids = _ids(12, 1)[None]
    pos = torch.arange(12)[None]
    with gated_delta.kernel("reference"):
        la = a.forward(ids, a.new_cache(1), position_ids=pos, logits_to_keep=0).logits
        lb = b.forward(ids, b.new_cache(1), position_ids=pos, logits_to_keep=0).logits
    assert torch.equal(la, lb)


# ------------------------------------------------------------------------------------------------- GPU
def _real(rank: int, model: str, prompt: str, n_new: int) -> dict:
    """One NCCL rank on the real checkpoint: TP1 (whole, this rank's GPU) and the shard; KL of a prefill and the
    greedy tokens of both decode states."""
    import time

    from kvt.config.load import load_model
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.models.base import Placement
    from kvt.models.qwen3_5 import Qwen35Adapter

    spec = load_model(model)
    t0 = time.time()
    sh = Qwen35Adapter.load(spec, tp_placement())
    t_load = time.time() - t0
    ref = Qwen35Adapter.load(spec, Placement(devices=(str(tp.device()),)))
    ids = torch.tensor([sh.tok.encode(prompt, add_special_tokens=False)])
    pos = torch.arange(ids.shape[1])[None]
    lr = ref.forward(ids, ref.new_cache(1), position_ids=pos, logits_to_keep=0).logits.float()
    ls = sh.forward(ids, sh.new_cache(1), position_ids=pos, logits_to_keep=0).logits.float()
    kl = torch.nn.functional.kl_div(ls.log_softmax(-1), lr.log_softmax(-1), log_target=True, reduction="none")
    kl = kl.sum(-1)
    toks, secs, margins = [], [], []
    for a in (ref, sh):
        st = a.new_decode_state(2, ids.shape[1] + n_new + 8)
        out = st.fill([0], [ids[0]])
        got, top2 = [int(out[0].argmax())], [out[0].float().topk(2).values]
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_new - 1):
            out = st.step(torch.tensor([got[-1]]), torch.ones(1, dtype=torch.bool))
            got.append(int(out[0].argmax()))
            top2.append(out[0].float().topk(2).values)
        torch.cuda.synchronize()
        secs.append(time.time() - t0)
        toks.append(got)
        margins.append([float(t[0] - t[1]) for t in top2])
    same = next((i for i, (x, y) in enumerate(zip(*toks, strict=True)) if x != y), n_new)
    grad = _real_grads(ref, sh, ids)
    return {"world": tp.world, "rank": rank, "tokens": int(ids.shape[1]), "kl_mean": float(kl.mean()),
            "kl_max": float(kl.max()), "argmax_agree": float((ls.argmax(-1) == lr.argmax(-1)).float().mean()),
            "greedy_equal_prefix": same, "n_new": n_new,
            "split_margin": None if same == n_new else round(min(margins[0][same], margins[1][same]), 4), "tp1_tokens": toks[0], "tp_tokens": toks[1],
            "load_s": round(t_load, 1), "decode_s_tp1": round(secs[0], 2), "decode_s_tp": round(secs[1], 2),
            "local_kv": sh.n_kv, "local_v_heads": sh.cache.slot("v_pre").heads, **grad}


def _real_grads(ref, sh, ids: torch.Tensor) -> dict[str, float]:  # noqa: ANN001
    """Stage-2 smoke on the real model: slot grads through a frozen bf16 prefix (first 2/3 of ``ids``), TP vs TP1's
    columns (max error / the layer's max grad, worst slot; and the worst per-layer cosine). The gated delta rule runs
    the kernel the probe picks (agreed over the ranks)."""
    import torch.nn.functional as F

    from kvt.dist.shard_deltanet import slot_plan

    prefix = 2 * ids.shape[1] // 3
    pos = torch.arange(ids.shape[1])[None]
    with torch.no_grad():
        pre = ref.to_slots(ref.forward(ids[:, :prefix], ref.new_cache(1), position_ids=pos[:, :prefix]).cache)
    mapped = [s for s in ref.cache.slots if s.mapped]
    grads = []
    for a, mine in ((ref, False), (sh, True)):
        a.train_mode = True
        leaf = {}
        for s in mapped:
            sub = slot_plan(sh.tp, s.name) if mine else None
            cols = slice(None) if sub is None else slice(sub.kv.start * s.head_dim, sub.kv.stop * s.head_dim)
            leaf[s.name] = [None if t is None else t[..., cols].detach().clone().requires_grad_() for t in pre[s.name]]
        cache = a.from_slots(leaf, positions=pos[0, :prefix], dtype=a.dtype, frozen=True)
        out = a.forward(ids[:, prefix:], cache, position_ids=pos[:, prefix:], logits_to_keep=0)
        out.logits.float().log_softmax(-1).max(-1).values.sum().backward()
        a.train_mode = False
        grads.append(leaf)
    err, cos = 0.0, 1.0
    for s in mapped:
        sub = slot_plan(sh.tp, s.name)
        cols = slice(sub.kv.start * s.head_dim, sub.kv.stop * s.head_dim)
        for a, b in zip(grads[0][s.name], grads[1][s.name], strict=True):
            if a is None:
                continue
            want, got = a.grad[..., cols].float(), b.grad.float()
            if sub.world > sub.n_kv:   # a replicated head: its grads add up over the ranks holding it (not summed here)
                continue
            err = max(err, _rel(got, want, a.grad))
            cos = min(cos, float(F.cosine_similarity(got.flatten(), want.flatten(), dim=0)))
    return {"grad_err": err, "grad_cos_min": cos}


GRAD_COS = 0.9        # worst per-layer slot-grad cosine, TP vs TP1 in bf16 (module doc); a wrong head cut gives ~0
SPLIT_MARGIN = 0.25   # bf16 logits of magnitude ~16-32 are spaced 0.125-0.25: a gap within that is a tie
PROMPT = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined a "
          "screw press with movable metal type. Within fifty years, presses had spread to more than two hundred "
          "cities across Europe, and the cost of books fell sharply. Historians argue that this change had three "
          "major consequences. First,")


@pytest.mark.skipif(os.environ.get("KVT_TP_GPU") != "1" or torch.cuda.device_count() < 2,
                    reason="GPU check: KVT_TP_GPU=1 and >= 2 CUDA devices")
@pytest.mark.parametrize(("model", "world"), [("qwen3.5-4b", 2), ("qwen3.5-4b", 4), ("qwen3.5-0.8b", 4)])
def test_gpu_qwen35(model: str, world: int) -> None:
    """The 4B at TP 2 / 4; the 0.8B at TP 4 replicates its 2 attention KV heads."""
    from kvt.config.load import load_model
    from kvt.pipeline.steps import fetch_weights

    if world > torch.cuda.device_count():
        pytest.skip(f"{world} GPUs")
    if fetch_weights(load_model(model), local_only=True) is None:
        pytest.skip(f"{model} weights not cached")
    got = spawn(_real, world, "nccl", model, PROMPT, 32)
    for g in got:
        print("Q35-TP " + json.dumps({k: v for k, v in g.items() if not k.endswith("_tokens")}), flush=True)
    r0 = got[0]
    assert all(g["tp_tokens"] == r0["tp_tokens"] for g in got), "ranks drew different tokens"
    assert r0["kl_mean"] < 1e-2 and r0["argmax_agree"] >= 0.95, r0
    # greedy: identical tokens, or a split only at a near tie (top-2 logit gap within bf16 noise: the tokens after it
    # follow different prefixes)
    assert r0["greedy_equal_prefix"] == r0["n_new"] or r0["split_margin"] <= SPLIT_MARGIN, r0
    assert all(g["grad_cos_min"] > GRAD_COS for g in got), [g["grad_cos_min"] for g in got]
