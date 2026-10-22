"""GLM tensor parallelism on the CPU (gloo, spawned ranks, tiny fp32 GLM-4.7-Flash ``glm4_moe_lite`` and GLM-5.3
``glm_moe_dsa`` with SPARSE DSA selection + top-2-of-4 routing, i.e. the expert-parallel sentinel path is live):
``MlaDsaAdapter`` loaded on ``tp_placement()`` (heads + experts + MLP columns streamed per rank, ``kvt.dist.mla``) vs
the unsharded TP1 load. Checked at 1e-5 relative (max-abs normalised): every position's logits, the RoPE-free slots
(replicated: no gather), o_proj inputs (gathered heads) and the attention mass (summed heads), 16 decode steps on
``MlaDecodeState`` (absorbed one-query steps; greedy tokens identical), and the slot gradients through a frozen
``from_slots`` prefix: each rank's gradient covers its query heads, their SUM over ranks (what ``GradSync`` does for
the one replicated KV head) is TP1's. Every rank returns bitwise-identical logits / tokens."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.dist.launch import spawn

THREADS = 4
T, CONT, N_DEC = 24, 6, 16
TOL = 1e-5


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_glm")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_glm")
    for name in ("glm4_moe_lite", "glm_moe_dsa_sparse"):
        build(name, root)
    return root


def _run(rank: int, root: str, name: str, experts: bool = False) -> dict:
    """One rank (or TP1 at world 1, in the test process): load, then logits / slots / probes / decode / grads.
    ``experts``: the expert-only split (``kvt.dist.mla.mla_mode`` forced; attention whole on every rank), an
    inference load (no gradients)."""
    from kvt.dist import mla, tp
    from kvt.dist.shard import tp_placement
    from kvt.models.mla_dsa import MlaDsaAdapter
    from tests.fixtures.tiny_models import build

    torch.manual_seed(0)
    fx = build(name, Path(root))
    mla.FORCE_MODE = "experts" if experts else None
    a = MlaDsaAdapter.load(fx.spec, tp_placement(), train=not experts)
    assert (a.tp is not None) == (tp.world > 1)
    a.model.float()
    out: dict = {"local_heads": a.model.model.layers[0].self_attn.num_heads}
    ids = fx.ids(T + CONT, seed=3)
    with torch.no_grad():
        pre = a.forward(ids[None, :T], a.new_cache(), position_ids=torch.arange(T)[None], logits_to_keep=0)
        out["logits"] = pre.logits[0].float().clone()
        slots = a.to_slots(pre.cache)
        out["slots"] = {s: [None if t is None else t.clone() for t in per] for s, per in slots.items()}
        out["o_in"] = torch.stack(a.o_proj_inputs(ids[None, :T], a.new_cache(), [0, 1]))
        out["mass"] = a.attention_mass(ids[None, :T], query_every=3, min_gap=2, sinks=1, stride=2, query_block=4)
    # decode: two rows from different prompts, N_DEC greedy absorbed steps
    with torch.no_grad():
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
    if experts:
        return out
    # slot gradients through a frozen prefix
    leaf = {s: [None if t is None else t.detach().clone().requires_grad_(s != "index") for t in per]
            for s, per in slots.items()}
    cache = a.from_slots(leaf, positions=torch.arange(T)[None], dtype=a.dtype, frozen=True)
    logits = a.forward(ids[None, T:], cache, position_ids=torch.arange(T, T + CONT)[None], logits_to_keep=0).logits
    w = torch.randn(logits.shape, generator=torch.Generator().manual_seed(5))
    (logits.float() * w).sum().backward()
    out["grads"] = {s: [None if t is None or t.grad is None else t.grad.clone() for t in leaf[s]]
                    for s in ("latent", "rope_k")}
    out["loss_logits"] = logits.detach().float().clone()
    return out


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float(), ref.detach().float()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


def _rank_check(rank: int, root: str, name: str, ref_path: str, experts: bool = False) -> dict:
    """One rank: :func:`_run`, then its errors against TP1's results (``ref_path``) as small numbers. Slot gradients
    are summed over the ranks first (collective)."""
    import hashlib

    from kvt.dist import tp

    got, ref = _run(rank, root, name, experts), torch.load(ref_path)
    keys = ("logits", "o_in", "mass", "dec_logits") + (() if experts else ("loss_logits",))
    err = {key: _rel(got[key], ref[key]) for key in keys}
    err["slots"] = max(_rel(g, r) for s, per in ref["slots"].items() for g, r in zip(got["slots"][s], per, strict=True)
                       if r is not None)
    err["grads"] = err["partial"] = 0.0
    for s in ("latent", "rope_k") if not experts else ():
        for g, r in zip(got["grads"][s], ref["grads"][s], strict=True):
            assert float(r.abs().max()) > 0
            err["partial"] = max(err["partial"], _rel(g, r))      # this rank's heads alone
            err["grads"] = max(err["grads"], _rel(tp.all_reduce(g.contiguous()), r))
    digest = hashlib.sha256(got["logits"].numpy().tobytes() + got["dec_logits"].numpy().tobytes()).hexdigest()
    return {"err": err, "tokens_equal": bool(torch.equal(got["dec_tokens"], ref["dec_tokens"])), "digest": digest,
            "heads": int(got["local_heads"]), "ref_heads": int(ref["local_heads"])}


@pytest.mark.parametrize(("name", "world"), [("glm4_moe_lite", 2), ("glm_moe_dsa_sparse", 2), ("glm_moe_dsa_sparse", 4)])
def test_glm_tp_equals_tp1(tiny_root: Path, tmp_path: Path, name: str, world: int) -> None:
    ref_path = tmp_path / "ref.pt"
    torch.save(_run(0, str(tiny_root), name), ref_path)
    got = spawn(_rank_check, world, "gloo", str(tiny_root), name, str(ref_path), threads=THREADS)
    for rank, g in enumerate(got):
        assert g["heads"] * world == g["ref_heads"], (rank, g)
        assert g["tokens_equal"], (rank, g)
        bad = {k: v for k, v in g["err"].items() if k != "partial" and v > TOL}
        assert not bad, (rank, g["err"])
        assert g["err"]["partial"] > 1e-3, (rank, g["err"])    # one rank's slot gradient is a partial sum
        assert g["digest"] == got[0]["digest"], rank          # every rank: bitwise the same logits


@pytest.mark.parametrize("world", [2, 4])
def test_flash_expert_only_equals_tp1(tiny_root: Path, tmp_path: Path, world: int) -> None:
    """The expert-only split (GLM-4.7-Flash's 20 heads on 8 ranks; forced here on the tiny model's 4): attention whole
    on every rank, experts / MLP widths split; logits, slots, o_proj inputs and attention mass (no gather / sum), decode
    tokens equal TP1's, and a training load refuses it."""
    ref_path = tmp_path / "ref.pt"
    torch.save(_run(0, str(tiny_root), "glm4_moe_lite", experts=True), ref_path)
    got = spawn(_rank_check, world, "gloo", str(tiny_root), "glm4_moe_lite", str(ref_path), True, threads=THREADS)
    for rank, g in enumerate(got):
        assert g["heads"] == g["ref_heads"], (rank, g)
        assert g["tokens_equal"], (rank, g)
        bad = {k: v for k, v in g["err"].items() if k != "partial" and v > TOL}
        assert not bad, (rank, g["err"])
        assert g["digest"] == got[0]["digest"], rank
    assert spawn(_train_refused, 2, "gloo", str(tiny_root), threads=THREADS) == [True, True]


def _train_refused(rank: int, root: str) -> bool:
    from kvt.dist import mla
    from kvt.dist.shard import tp_placement
    from kvt.models.mla_dsa import MlaDsaAdapter
    from tests.fixtures.tiny_models import build

    mla.FORCE_MODE = "experts"
    try:
        MlaDsaAdapter.load(build("glm4_moe_lite", Path(root)).spec, tp_placement(), train=True)
    except ValueError as e:
        return "inference only" in str(e)
    return False


def test_tp_dims_glm53() -> None:
    """The per-rank sizing of GLM-5.3 (config only): ~745 GB in all, a few GB replicated, 64 heads, 256 experts."""
    from transformers import GlmMoeDsaConfig

    from kvt.dist.mla import tp_dims

    cfg = GlmMoeDsaConfig(hidden_size=6144, num_hidden_layers=78, num_attention_heads=64, num_key_value_heads=64,
                          q_lora_rank=2048, kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64,
                          v_head_dim=256, index_n_heads=32, index_head_dim=128, intermediate_size=12288,
                          moe_intermediate_size=2048, n_routed_experts=256, n_shared_experts=1,
                          first_k_dense_replace=3, vocab_size=154880)
    d = tp_dims(cfg, "fp8_native")
    assert d["n_q"] == 64 and d["n_experts"] == 256
    assert 700e9 < d["total_bytes"] < 790e9, d
    assert 4e9 < d["replicated_bytes"] < 10e9, d


# ------------------------------------------------------------------------------------------------- GPU checks
# Not collected by pytest: run on a GPU pod under the GPU lock, one process (TP1) or torchrun (TPN), e.g.
#   python tests/tp/test_glm.py run glm4.7-flash /tmp/f_tp1.pt                       (CUDA_VISIBLE_DEVICES=0)
#   python -m torch.distributed.run --standalone --nproc-per-node 4 tests/tp/test_glm.py run glm4.7-flash /tmp/f_tp4.pt
#   python tests/tp/test_glm.py compare /tmp/f_tp1.pt /tmp/f_tp4.pt
# GLM-5.3 truncated to its first layers: ``prep5 <download dir> <dir> <layers>`` writes a checkpoint dir of the
# downloaded shards (truncated config + index); ``run glm5.3@<dir> <out>`` loads it under the glm5.3 spec.
PROMPT = ("The history of the transistor begins in 1947 at Bell Labs, where John Bardeen, Walter Brattain and William "
          "Shockley demonstrated the first point-contact device. Over the following decades")


def _gpu_spec(name: str):  # noqa: ANN202 - a ModelSpec
    import dataclasses

    from kvt.models import registry

    model, _, local = name.partition("@")
    spec = registry.model_spec(model)
    if not local:
        return spec
    cfg = registry.hf_config(dataclasses.replace(spec, hf_id=local))
    geometry = dict(spec.geometry, layers=int(cfg.num_hidden_layers))
    if "index_layers" in geometry:
        geometry["index_layers"] = sum(t == "full" for t in cfg.indexer_types[: cfg.num_hidden_layers])
    return dataclasses.replace(spec, name=f"{model}-L{cfg.num_hidden_layers}", hf_id=local, tokenizer_id=local,
                               geometry=geometry)


def _gpu_prep5(src: str, dst: str, layers: int) -> None:
    """A checkpoint dir of the first ``layers`` decoder layers of a (partial) GLM-5.3 download: truncated config and
    index (only tensors of the kept layers + embedding / norm / head, every one in a downloaded shard), shards and
    tokenizer files linked."""
    import json
    import os
    import re

    s, d = Path(src), Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((s / "config.json").read_text())
    cfg["num_hidden_layers"] = layers
    for key in ("indexer_types", "mlp_layer_types"):
        if isinstance(cfg.get(key), list):
            cfg[key] = cfg[key][:layers]
    cfg["num_nextn_predict_layers"] = 0
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    index = json.loads((s / "model.safetensors.index.json").read_text())
    keep = {}
    for k, f in index["weight_map"].items():
        m = re.match(r"model\.layers\.(\d+)\.", k)
        if (m is None or int(m.group(1)) < layers):
            if not (s / f).exists():
                raise FileNotFoundError(f"{k} lives in {f}, not downloaded")
            keep[k] = f
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": index.get("metadata", {}),
                                                                "weight_map": keep}, indent=1))
    for f in {*keep.values(), "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}:
        if (s / f).exists() and not (d / f).exists():
            os.symlink(s / f, d / f)
    print(f"{d}: {layers} layers, {len(keep)} tensors in {len(set(keep.values()))} shards")


def _gpu_run(name: str, out_path: str, n_new: int = 32, repeat: int = 1) -> None:
    """Load ``name`` (TP = the torchrun world), then: the prompt's last-token logits, ``n_new`` greedy tokens on the
    decode state (absorbed one-query steps) with the mean step time (``repeat`` copies of the prompt: past
    ``index_topk`` tokens the DSA selection is sparse), and the latent / rope-key gradients of the continuation's
    next-token cross-entropy through a frozen 64-token prefix (summed over ranks; FP8: under ``grad_context``).
    Rank 0 saves them to ``out_path``."""
    import os
    import time

    from kvt.dist import mla, tp
    from kvt.dist.shard import tp_placement
    from kvt.models.mla_dsa import MlaDsaAdapter

    tp.init_from_env()
    spec = _gpu_spec(name)
    t0 = time.time()
    experts = os.environ.get("TPGLM_MODE") == "experts"     # the expert-only split (inference: no gradients)
    mla.FORCE_MODE = "experts" if experts else None
    a = MlaDsaAdapter.load(spec, tp_placement(), train=not experts)
    impl = os.environ.get("TPGLM_EXPERTS")      # noise-floor runs: another experts kernel
    if impl:
        a.model.set_experts_implementation(impl)
    torch.cuda.synchronize()
    load_s = time.time() - t0
    tok = a.tok
    text = " ".join([PROMPT] * repeat)
    ids = [tok.convert_tokens_to_ids(t) for t in spec.seq_prefix] + tok.encode(text, add_special_tokens=False)
    ids_t = torch.tensor(ids)
    res: dict = {"world": tp.world, "load_s": load_s, "mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                 "experts_impl": str(getattr(a.model.config, "_experts_implementation", None)),
                 "dtypes": sorted({f"{type(m).__name__}:{p.dtype}" for m in a.model.modules()
                                   for p in m.parameters(recurse=False)})}
    with torch.no_grad():
        pre = a.prefill(ids_t[None])
        res["logits"] = pre.logits[0, -1].float().cpu()
        ds = a.new_decode_state(1, len(ids) + n_new + 2)
        ds.insert(0, pre.cache, len(ids))
        nxt = int(pre.logits[0, -1].argmax())
        toks, steps = [nxt], []
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(n_new - 1):
            lg = ds.step(torch.tensor([nxt]), torch.tensor([True]))
            steps.append(lg[0].float().cpu())
            nxt = int(lg[0].argmax())
            toks.append(nxt)
        torch.cuda.synchronize()
        res["step_ms"] = (time.time() - t1) / max(1, n_new - 1) * 1e3
    res["tokens"], res["step_logits"] = toks, torch.stack(steps)
    res["text"] = tok.decode(toks)
    res["grads"] = None
    # slot gradients through a frozen prefix (stage-2 shape). Head split: each rank's gradient covers its query heads
    # (summed over ranks, as GradSync does). Expert-only split: attention whole, so every rank's gradient is already
    # whole (rank 0's is kept; ``grad_rank_spread`` = how far the ranks' copies are from their mean).
    P = 64     # a run-independent sequence (never the greedy tokens: they may part)
    full = torch.tensor((ids * (1 + 96 // len(ids)))[:96])
    if P:
        with torch.no_grad():
            slots = a.to_slots(a.prefill(full[None, :P]).cache)
        res["slots"] = {s: [t.float().cpu() for t in slots[s]] for s in ("latent", "rope_k")}
        leaf = {s: [None if t is None else t.detach().clone().requires_grad_(s != "index") for t in per]
                for s, per in slots.items()}
        with a.grad_context():
            cache = a.from_slots(leaf, positions=torch.arange(P)[None], dtype=a.dtype, frozen=True)
            lg = a.forward(full[None, P:], cache, position_ids=torch.arange(P, len(full))[None],
                           logits_to_keep=0).logits
            target = full[P + 1:].to(lg.device)        # stage-2 shape: next-token cross-entropy of the continuation
            torch.nn.functional.cross_entropy(lg[0, :-1].float(), target).backward()
        if experts and tp.world > 1:
            spread = 0.0
            for s in ("latent", "rope_k"):
                for t in leaf[s]:
                    g = t.grad.float()
                    mean = tp.all_reduce(g.clone()) / tp.world
                    spread = max(spread, float((g - mean).norm() / mean.norm()))
            res["grad_rank_spread"] = spread
            res["grads"] = {s: [t.grad.float().cpu() for t in leaf[s]] for s in ("latent", "rope_k")}
        else:
            res["grads"] = {s: [tp.all_reduce(t.grad.float().contiguous()).cpu() for t in leaf[s]]
                            for s in ("latent", "rope_k")}
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    peaks = tp.all_gather(torch.tensor([res["peak_gb"]], device=tp.device()), 0) if tp.world > 1 else None
    if tp.is_main:
        if peaks is not None:
            res["peak_gb_ranks"] = peaks.cpu().tolist()
        torch.save(res, out_path)
        skip = ("logits", "step_logits", "grads", "slots", "dtypes")
        print({k: v for k, v in res.items() if k not in skip}, flush=True)
    tp.shutdown()


def _gpu_compare(ref_path: str, got_path: str) -> None:
    """KL(ref || got) of the last-token logits and of each decode step's logits (teacher-forced on ref's tokens only
    while the greedy tokens agree), token agreement, and the slot-gradient relative errors."""
    ref, got = torch.load(ref_path), torch.load(got_path)

    def kl(p: torch.Tensor, q: torch.Tensor) -> float:
        lp, lq = p.float().log_softmax(-1), q.float().log_softmax(-1)
        return float((lp.exp() * (lp - lq)).sum())

    same = 0
    while same < len(ref["tokens"]) and ref["tokens"][same] == got["tokens"][same]:
        same += 1
    step_kl = [kl(r, g) for r, g in zip(ref["step_logits"][:max(0, same - 1)], got["step_logits"], strict=False)]
    grads = ref["grads"] is not None and got["grads"] is not None
    gerr = {s: max(float((g - r).norm() / r.norm()) for g, r in zip(got["grads"][s], ref["grads"][s], strict=True))
            for s in ("latent", "rope_k")} if grads else None
    serr = {s: max(float((g - r).norm() / r.norm()) for g, r in zip(got["slots"][s], ref["slots"][s], strict=True))
            for s in ("latent", "rope_k")} if "slots" in ref and "slots" in got else None
    print({"world": (ref["world"], got["world"]), "last_kl": kl(ref["logits"], got["logits"]),
           "slot_rel_err_max": serr, "grad_rank_spread": got.get("grad_rank_spread"),
           "last_top1_equal": int(ref["logits"].argmax()) == int(got["logits"].argmax()),
           "tokens_equal": f"{same}/{len(ref['tokens'])}", "max_step_kl": max(step_kl, default=0.0),
           "grad_rel_err_max": gerr, "step_ms": (round(ref["step_ms"], 1), round(got["step_ms"], 1)),
           "load_s": (round(ref["load_s"]), round(got["load_s"])), "peak_gb": (ref["peak_gb"], got["peak_gb"]),
           "experts_impl": (ref["experts_impl"], got["experts_impl"]), "dtypes_equal": ref["dtypes"] == got["dtypes"]})
    if ref["dtypes"] != got["dtypes"]:
        print("dtypes ref only:", sorted(set(ref["dtypes"]) - set(got["dtypes"])), "got only:",
              sorted(set(got["dtypes"]) - set(ref["dtypes"])))
    for s in ("latent", "rope_k") if grads else ():
        print(s, "grad rel err per layer:", [round(float((g - r).norm() / r.norm()), 3)
                                             for g, r in zip(got["grads"][s], ref["grads"][s], strict=True)])
    print("ref:", repr(ref["text"]), "\ngot:", repr(got["text"]))


if __name__ == "__main__":
    import sys

    cmd, *rest = sys.argv[1:]
    if cmd == "prep5":
        _gpu_prep5(rest[0], rest[1], int(rest[2]))
    elif cmd == "run":
        _gpu_run(rest[0], rest[1], repeat=int(rest[2]) if len(rest) > 2 else 1)
    elif cmd == "compare":
        _gpu_compare(rest[0], rest[1])
    else:
        raise SystemExit(f"unknown command {cmd!r}")
