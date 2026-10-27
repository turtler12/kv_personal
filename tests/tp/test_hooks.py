"""Tensor-parallel capability hooks, the GQA MLP refusal and the TP layout table (CPU; gloo ranks spawned by
``tests.tp.launch.spawn``, tiny fp32 models from ``tests.fixtures.tiny_models``; 1e-5 relative against the unsharded
model in the same process).

* Hooks of a head-sharded receiver give TP 1's FULL-head results: ``attention_probe`` (q / k / v of every head, the
  o_proj output and the whole W_O: HeteroFold's teacher), ``attention_mass`` (per KV group: rwridge), ``o_proj_inputs``
  and ``per_layer_capture`` (attn_out / attn_probs / hidden: the per-layer stage-2 losses), values and the gradient a
  loss on them sends into a frozen prefix (TP 2; TP 4 replicates the 2 KV heads).
* A GQA MLP that is neither dense nor a transformers MoE block is refused by ``kvt.dist.shard`` (MoE blocks are expert
  parallel, ``kvt.dist.moe``; ``tests/tp/test_hy3.py``).
* ``tp_layout`` / ``plan_layout`` on four pod descriptions (8x141, 4x288, 8x180, 4x141) for Qwen3, Mistral, GLM
  (MLA + MoE; the source sharded when it does not fit replicated), Hy3 (GQA + MoE) and Qwen3.5 (head limits), from
  configs holding the pinned checkpoints' numbers.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.tp.launch import spawn

TOL = 1e-5
THREADS = 4


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (inherited by the spawned ranks)."""
    base = tmp_path_factory.mktemp("kvt_roots_tp_hooks")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny checkpoints, written once here so the ranks only read them."""
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_hooks")
    for name in ("qwen3", "mistral3"):
        build(name, root)
    return root


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    if got.shape != ref.shape:
        return float("inf")
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


def _adapter(spec, placement):  # noqa: ANN001, ANN202
    from kvt.models.gqa import GqaAdapter, load_text_model

    model, dmap = load_text_model(spec, placement, dtype=torch.float32)
    return GqaAdapter.from_model(spec, model, dmap, placement)


def _pair(root: str, name: str):  # noqa: ANN202
    from kvt.dist.shard import tp_placement
    from kvt.models.base import Placement
    from tests.fixtures.tiny_models import build

    fx = build(name, Path(root))
    return fx, _adapter(fx.spec, Placement(devices=("cpu",))), _adapter(fx.spec, tp_placement())


def _prefix_grads(ref, sh, ids: torch.Tensor, prefix: int, loss) -> dict[str, float]:  # noqa: ANN001
    """Gradients ``loss(adapter, trace-producing forward)`` sends into a frozen prefix built from TP 1's slots: the
    sharded adapter's local slot columns get TP 1's columns (summed over the ranks of a replicated KV head)."""
    from kvt.dist import tp
    from kvt.dist.shard import kv_slice

    plan, hd = sh.tp, ref.head_dim
    cols = slice(plan.kv.start * hd, plan.kv.stop * hd)
    pos = torch.arange(ids.shape[1])[None]
    with torch.no_grad():
        pre = ref.to_slots(ref.forward(ids[:, :prefix], ref.new_cache(1), position_ids=pos[:, :prefix]).cache)
    grads = []
    for a, mine in ((ref, False), (sh, True)):
        a.train_mode = True
        leaf = {k: [(t[..., cols] if mine else t).detach().clone().requires_grad_() for t in pre[k]] for k in pre}
        cache = a.from_slots(leaf, positions=pos[0, :prefix], dtype=torch.float32, frozen=True)
        loss(a, lambda a=a, cache=cache: a.forward(ids[:, prefix:], cache, position_ids=pos[:, prefix:],
                                                   logits_to_keep=0)).backward()
        a.train_mode = False
        grads.append(leaf)
    owners = torch.tensor([kv_slice(ref.n_kv, tp.world, r).start for r in range(tp.world)])
    errs = {}
    for k in ("k", "v"):
        for layer, (a, b) in enumerate(zip(grads[0][k], grads[1][k], strict=True)):
            every = tp.all_gather(b.grad[None], dim=0)
            summed = every[owners == plan.kv.start].sum(0) if tp.world > ref.n_kv else b.grad
            errs[f"prefix grad {k}{layer}"] = _rel(summed, a.grad[..., cols])
    return errs


def _trace_loss(layers: tuple[int, ...]):  # noqa: ANN202
    """A per-layer stage-2 style loss: attention maps and outputs of ``layers`` through ``per_layer_capture``."""
    def loss(a, run):  # noqa: ANN001, ANN202
        with a.per_layer_capture(layers, attn_out=True, attn_probs=True, hidden=False) as tr:
            out = run()
        total = out.logits.float().logsumexp(-1).sum()
        for i in layers:
            total = total + tr.attn_probs[i].square().sum() * 10 + tr.attn_out[i].square().mean()
        return total
    return loss


# ------------------------------------------------------------------------------------------------- rank workers
def _hooks(rank: int, root: str, name: str) -> dict[str, float]:
    """One rank: every capability hook of the sharded adapter against TP 1's."""
    from kvt.dist import tp

    fx, ref, sh = _pair(root, name)
    assert sh.tp is not None and sh.n_heads == ref.n_heads // tp.world
    errs: dict[str, float] = {}
    layers = tuple(range(ref.cache.n_layers))
    ids = fx.ids(20, seed=5)[None]
    qpos = torch.tensor([6, 13, 19])
    p1, p2 = ref.attention_probe(ids, layers, qpos), sh.attention_probe(ids, layers, qpos)
    errs["probe scaling"] = abs(p1.scaling - p2.scaling)
    for f in ("q", "k", "v", "o", "w_o"):
        for j, (a, b) in enumerate(zip(getattr(p1, f), getattr(p2, f), strict=True)):
            errs[f"probe {f}{j}"] = _rel(b, a)
    kw = {"query_every": 3, "min_gap": 4, "sinks": 1, "stride": 2, "query_block": 4}
    errs["attention_mass"] = _rel(sh.attention_mass(ids, **kw), ref.attention_mass(ids, **kw))
    short = fx.ids(3, seed=6)[None]       # no long-range query: all-zero mass of the whole model's shape
    errs["attention_mass short"] = _rel(sh.attention_mass(short, **kw), ref.attention_mass(short, **kw))
    pos = torch.arange(12)[None]
    c1 = ref.forward(ids[:, :12], ref.new_cache(1), position_ids=pos).cache
    c2 = sh.forward(ids[:, :12], sh.new_cache(1), position_ids=pos).cache
    for j, (a, b) in enumerate(zip(ref.o_proj_inputs(ids[:, 12:15], c1, list(layers)),
                                   sh.o_proj_inputs(ids[:, 12:15], c2, list(layers)), strict=True)):
        errs[f"o_proj_inputs {j}"] = _rel(b, a)
    full = torch.arange(20)[None]
    traces = []
    for a in (ref, sh):
        with torch.no_grad(), a.per_layer_capture(layers, attn_out=True, attn_probs=True, hidden=True) as tr:
            a.forward(ids, a.new_cache(1), position_ids=full)
        traces.append(tr)
    for i in layers:
        for f in ("attn_out", "attn_probs", "hidden"):
            errs[f"per_layer {f}{i}"] = _rel(getattr(traces[1], f)[i], getattr(traces[0], f)[i])
    errs.update(_prefix_grads(ref, sh, fx.ids(30, seed=7)[None], 18, _trace_loss(layers)))
    return errs


def _check(results: list[dict[str, float]]) -> None:
    for rank, errs in enumerate(results):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"


# ------------------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize(("name", "world"), [("qwen3", 2), ("mistral3", 2), ("qwen3", 4)])
def test_hooks_give_the_full_head_result(tiny_root: Path, name: str, world: int) -> None:
    _check(spawn(_hooks, world, "gloo", str(tiny_root), name, threads=THREADS))


def test_unknown_gqa_mlp_is_refused() -> None:
    """``shard_plan`` / ``shard_gqa_model`` refuse an MLP that is neither a dense gate / up / down block nor a
    transformers MoE block (no process group: the plan is computed before anything is cut)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from kvt.dist.shard import shard_gqa_model, shard_plan

    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8)
    model = Qwen3ForCausalLM(cfg)
    assert shard_plan(model, 0, 2).cuts               # dense: planned
    model.model.layers[1].mlp = torch.nn.Sequential(torch.nn.Linear(32, 32))
    with pytest.raises(ValueError, match="neither a dense MLP"):
        shard_plan(model, 0, 2)
    with pytest.raises(ValueError, match="neither a dense MLP"):
        shard_gqa_model(model, rank=0, world=2)


# ------------------------------------------------------------------------------------------------- layouts
def _cfg(model_type: str, **kw: object) -> SimpleNamespace:
    return SimpleNamespace(model_type=model_type, **kw)


_GLM = dict(kv_lora_rank=512, qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256, n_shared_experts=1,
            vocab_size=154880, tie_word_embeddings=False)
CONFIGS = {   # the numbers of the pinned checkpoints' config.json (what tp_dims reads)
    "qwen3-1.7b": _cfg("qwen3", num_attention_heads=16, num_key_value_heads=8, head_dim=128, hidden_size=2048,
                       intermediate_size=6144, num_hidden_layers=28, vocab_size=151936, tie_word_embeddings=True),
    "qwen3-8b": _cfg("qwen3", num_attention_heads=32, num_key_value_heads=8, head_dim=128, hidden_size=4096,
                     intermediate_size=12288, num_hidden_layers=36, vocab_size=151936, tie_word_embeddings=False),
    "ministral-3b": _cfg("ministral3", num_attention_heads=32, num_key_value_heads=8, head_dim=128, hidden_size=3072,
                         intermediate_size=9216, num_hidden_layers=26, vocab_size=131072, tie_word_embeddings=True),
    "mistral-128b": _cfg("ministral3", num_attention_heads=96, num_key_value_heads=8, head_dim=128, hidden_size=12288,
                         intermediate_size=28672, num_hidden_layers=88, vocab_size=131072, tie_word_embeddings=False),
    "glm4.7-flash": _cfg("glm4_moe_lite", num_attention_heads=20, num_key_value_heads=20, hidden_size=2048,
                         intermediate_size=10240, num_hidden_layers=47, q_lora_rank=768, n_routed_experts=64,
                         moe_intermediate_size=1536, **_GLM),
    "glm5.3": _cfg("glm_moe_dsa", num_attention_heads=64, num_key_value_heads=64, hidden_size=6144,
                   intermediate_size=12288, num_hidden_layers=78, q_lora_rank=2048, n_routed_experts=256,
                   moe_intermediate_size=2048, index_n_heads=32, index_head_dim=128, **_GLM),
    "qwen3.5-0.8b": _cfg("qwen3_5_text", num_attention_heads=8, num_key_value_heads=2, head_dim=256, hidden_size=1024,
                         intermediate_size=3584, num_hidden_layers=24, vocab_size=248320, tie_word_embeddings=True,
                         linear_num_key_heads=16, linear_num_value_heads=16),
    "qwen3.5-4b": _cfg("qwen3_5_text", num_attention_heads=16, num_key_value_heads=4, head_dim=256, hidden_size=2560,
                       intermediate_size=9216, num_hidden_layers=32, vocab_size=248320, tie_word_embeddings=True,
                       linear_num_key_heads=16, linear_num_value_heads=32,
                       layer_types=["linear_attention"] * 3 + ["full_attention"]),
    "hy-1.8b": _cfg("hunyuan_v1_dense", num_attention_heads=16, num_key_value_heads=4, head_dim=128, hidden_size=2048,
                    intermediate_size=6144, num_hidden_layers=32, vocab_size=120818, tie_word_embeddings=True),
    "hy3": _cfg("hy_v3", num_attention_heads=64, num_key_value_heads=8, head_dim=128, hidden_size=4096,
                intermediate_size=13312, num_hidden_layers=80, vocab_size=120832, tie_word_embeddings=False,
                num_experts=192, num_shared_experts=1, moe_intermediate_size=1536),
}
PAIRS = {"qwen": ("qwen3-1.7b", "qwen3-8b"), "mistral": ("ministral-3b", "mistral-128b"),
         "glm": ("glm4.7-flash", "glm5.3"), "qwen35": ("qwen3.5-0.8b", "qwen3.5-4b"), "hy": ("hy-1.8b", "hy3")}
# (pair, pod, train) -> (gpus, tp, source sharded) of "auto"; None = no layout fits (a plan error)
AUTO = {
    ("mistral", "8x141", True): (4, 4, False), ("mistral", "4x288", True): (2, 2, False),
    ("mistral", "4x141", True): (4, 4, False),
    ("mistral", "8x180", True): (4, 4, False),   # TP 2 (156.3 GB) fits only the lean TP_RESERVE: auto keeps 25 %
    ("mistral", "4x141", False): (4, 4, False),
    ("glm", "8x141", True): (8, 8, True),         # TP 8, Flash expert-only: 119.8 GB per rank <= 123.4 usable
    ("glm", "8x141", False): (8, 8, True),        # (TP_RESERVE 0.125)
    ("glm", "4x288", True): (4, 4, True),         # 218 GB per rank <= 252 usable at TP 4 (heads; Flash 5 heads/rank)
    ("glm", "4x288", False): (4, 4, True),        # the 60 GB source does not fit replicated: sharded too
    ("glm", "8x180", True): (8, 8, True),         # Flash (60 GB) does not fit replicated next to the TP 8 shard: its
    ("glm", "8x180", False): (8, 8, True),        # experts split 8 ways, its 20 heads whole per rank (expert-only)
    ("glm", "4x141", True): None,
    ("hy", "4x288", True): (4, 4, False),         # Hy3 590 GB: 149 GB per rank at TP 4, the 1.8B replicated
    ("hy", "4x288", False): (4, 4, False),
    ("hy", "8x141", True): (8, 8, False),
    ("hy", "8x180", True): (8, 8, False),
    ("hy", "4x141", True): None,                  # needs 6 GPUs of 141 GB
}


def _models():  # noqa: ANN202
    from kvt.config.load import load_models

    return load_models()


@pytest.mark.parametrize("key", list(AUTO))
def test_auto_layout_table(key: tuple[str, str, bool]) -> None:
    from kvt.models.placement import Gpus, LayoutError
    from kvt.models.placement import tp_layout as plan_layout

    pair, pod, train = key
    models = _models()
    src, recv = (models[m] for m in PAIRS[pair])
    gpus = Gpus.parse(pod)
    if AUTO[key] is None:
        with pytest.raises(LayoutError):
            plan_layout(src, recv, gpus, 32768, train=train, degree="auto", hf_config=lambda s: CONFIGS[s.name])
        return
    lay = plan_layout(src, recv, gpus, 32768, train=train, degree="auto", hf_config=lambda s: CONFIGS[s.name])
    assert (lay.gpus, lay.tp, lay.source_tp) == AUTO[key], str(lay)
    if lay.tp > 1:
        assert lay.source == lay.receiver == tuple(range(lay.tp)) and ("sharded" if lay.source_tp else "replicated") \
            in str(lay)


def test_one_gpu_pairs_and_explicit_degrees() -> None:
    from kvt.models.placement import Gpus, LayoutError, tp_dims
    from kvt.models.placement import tp_layout as plan_layout

    models = _models()

    def lay(pair: str, pod: str, degree: object, train: bool = True):  # noqa: ANN202
        src, recv = (models[m] for m in PAIRS[pair])
        return plan_layout(src, recv, Gpus.parse(pod), 32768, train=train, degree=degree,  # type: ignore[arg-type]
                           hf_config=lambda s: CONFIGS[s.name])

    for pair in ("qwen", "qwen35"):     # fit one GPU everywhere: today's single-GPU path
        for pod in ("8x141", "4x288", "8x180", "4x141"):
            got = lay(pair, pod, "auto")
            assert (got.gpus, got.tp) == (1, 1)
    assert (lay("qwen", "4x141", 2).tp, lay("qwen", "4x141", 4).tp) == (2, 4)
    assert (lay("qwen35", "4x141", 4).tp, lay("qwen35", "8x141", 8).tp) == (4, 8)
    assert lay("mistral", "8x141", 8).tp == 8 and lay("mistral", "4x141", "off").tp == 1
    on_h200 = lay("glm", "8x141", 8)             # Flash expert-only (attention whole): within TP_RESERVE
    assert (on_h200.tp, on_h200.source_tp) == (8, True) and "OVER" not in on_h200.note
    forced = lay("glm", "8x130", 8)              # explicit: into the reserve, never past the GPU
    assert (forced.tp, forced.source_tp) == (8, True) and "OVER" in forced.note
    with pytest.raises(LayoutError):
        lay("glm", "4x141", 4)                   # 207 GB per rank > 141
    with pytest.raises(LayoutError):
        lay("qwen", "4x141", 3)                  # 8 KV heads do not split 3 ways
    # head limits: Qwen3.5's DeltaNet value heads bound it; GLM's experts / heads
    q35, glm, flash = (tp_dims(CONFIGS[m], models[m].weights) for m in ("qwen3.5-4b", "glm5.3", "glm4.7-flash"))
    assert [q35.mode(n) for n in (2, 4, 8, 16, 32)] == ["heads", "heads", "heads", "heads", None]
    assert "16" in q35.why(32) or "32" in q35.why(32)
    assert [glm.mode(n) for n in (2, 4, 8, 16)] == ["heads"] * 4 and flash.mode(4) == "heads"
    assert flash.mode(8) == "experts" and flash.mode(128) is None and "experts" in flash.why(128)
    assert glm.kv_heads is None and glm.kv_share(8) == 1.0 and q35.kv_share(8) == 1 / 4
    w = models["glm5.3"].weight_gb * 1e9
    assert glm.rank_bytes(w, 8) == pytest.approx(glm.replicated_bytes + (w - glm.replicated_bytes) / 8)
    assert 5e9 < glm.replicated_bytes < 7e9 and 10e9 < glm.attention_bytes < 13e9   # tables + MLA down-proj / indexer


def test_expert_only_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """A family whose loader splits the experts over a world that does not split its heads (``EXPERT_ONLY_TYPES``):
    attention whole on every rank; GLM-4.7-Flash sharded that way next to GLM-5.3 on 8 B200 / 8 H200."""
    from kvt.models import placement as P
    from kvt.models.placement import tp_layout as plan_layout

    monkeypatch.setattr(P, "EXPERT_ONLY_TYPES", frozenset({"glm4_moe_lite"}))
    models = _models()
    flash = P.tp_dims(CONFIGS["glm4.7-flash"], "bf16")
    assert flash.mode(8) == "experts"
    w = models["glm4.7-flash"].weight_gb * 1e9
    whole = flash.replicated_bytes + flash.attention_bytes
    assert flash.rank_bytes(w, 8) == pytest.approx(whole + (w - whole) / 8) and flash.kv_share(8) == 1.0
    src, recv = models["glm4.7-flash"], models["glm5.3"]
    for pod in ("8x180", "8x141"):
        for train in (True, False):
            lay = plan_layout(src, recv, P.Gpus.parse(pod), 32768, train=train, degree="auto",
                              hf_config=lambda s: CONFIGS[s.name])
            assert (lay.gpus, lay.tp, lay.source_tp) == (8, 8, True), str(lay)
    forced = plan_layout(src, recv, P.Gpus.parse("8x130"), 32768, train=True, degree=8,
                         hf_config=lambda s: CONFIGS[s.name])
    assert (forced.tp, forced.source_tp) == (8, True) and "OVER" in forced.note


def test_rank_source_tp_matches_the_plan() -> None:
    from kvt.models.placement import Gpus, rank_source_tp

    models = _models()
    for pair, pod, train in (("glm", "4x288", False), ("mistral", "4x141", True)):
        src, recv = (models[m] for m in PAIRS[pair])
        gpus = Gpus.parse(pod)
        want = AUTO[(pair, pod, train)]
        assert want is not None
        got = rank_source_tp(src, recv, 32768, train=train, world=want[1], gpus=gpus,
                             hf_config=lambda s: CONFIGS[s.name])
        assert got == want[2]
    # no CUDA: replicated
    assert not rank_source_tp(models["glm4.7-flash"], models["glm5.3"], 32768, train=True, world=8,
                              gpus=Gpus(8, None), hf_config=lambda s: CONFIGS[s.name])


def test_source_shards_only_when_its_slots_are_whole() -> None:
    """A source is sharded only when a sharded copy still yields the whole model's slots (MLA: the latent replicated):
    the map and both bridges read whole source slots. A GQA source that does not fit replicated next to the receiver
    shard is never head-sharded (no tensor-parallel layout with ``source_tp`` for it)."""
    from kvt.models.placement import Gpus, LayoutError, tp_dims
    from kvt.models.placement import tp_layout as plan_layout

    models = _models()
    flash, ministral = (tp_dims(CONFIGS[m], models[m].weights) for m in ("glm4.7-flash", "ministral-3b"))
    assert flash.shards_as_source(4) and flash.shards_as_source(8)   # 20 heads: 4 ways; 8: expert-only, slots whole
    assert ministral.mode(4) == "heads" and not ministral.shards_as_source(4)
    src, recv = models["ministral-3b"], models["mistral-128b"]
    for pod in ("8x48", "8x56", "8x64", "4x96"):    # too small for the 7 GB source next to the receiver shard
        try:
            lay = plan_layout(src, recv, Gpus.parse(pod), 32768, train=True, degree="auto",
                              hf_config=lambda s: CONFIGS[s.name])
        except LayoutError:
            continue
        assert not lay.source_tp, (pod, str(lay))
