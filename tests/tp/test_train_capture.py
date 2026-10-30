"""Tensor-parallel stage 2 and stage-1 capture on the CPU (gloo, spawned ranks; ``docs/TP.md``): a tiny Qwen3 pair
whose receiver is head-sharded (TP 2: one KV head per rank; TP 4: two ranks per KV head) against the unsharded
receiver in the same process.

* Stage 2: one step's loss (KL + per-layer attention-map term, so ``per_layer_capture`` gathers heads) and every
  adapter gradient after :class:`~kvt.train.parallel.GradSync` (shared parameters whole, sliced ones = TP 1's columns),
  the global-norm clip, then three ``train_loop`` steps with held-out checks: the gathered folded map, the curve and
  the best step equal TP 1's; a re-run resumes every rank's own checkpoint.
* Stage-1 capture: the moments of the whole receiver from sharded prefills (slot-cache miss, then hit of the entry
  rank 0 wrote) equal TP 1's; ``attention_probe`` / ``o_proj_inputs`` / ``attention_mass`` return the whole model's.

Tolerance 1e-5 relative (to the max of the reference tensor), as tests/tp/test_core.py; the moments sum features
rounded to bf16 (``kvt.stats.moments.round_features``), where a 1e-6 difference of the gathered slots flips single
roundings: they are held to ``MOMENT_TOL``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn

TOL = 1e-5
LOOP_TOL = 1e-4      # after AdamW steps (sign-like first updates amplify float noise of near-zero gradients)
MOMENT_TOL = 1e-3    # sums of bf16-rounded features (a flipped rounding is ~4e-3 of one feature)


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_train")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_train")
    build("qwen3", root)
    return root


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    if got.shape != ref.shape:
        return float("inf")
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12)) if ref.numel() else 0.0


# ------------------------------------------------------------------------------------------------- shared helpers
def _adapter(spec, placement, *, train: bool = False):  # noqa: ANN001, ANN202
    from kvt.models.gqa import GqaAdapter, load_text_model

    model, dmap = load_text_model(spec, placement, dtype=torch.float32)
    a = GqaAdapter.from_model(spec, model, dmap, placement)
    a.train_mode = train
    return a


def _pair(root: str, *, train: bool = False):  # noqa: ANN202
    """(fixture, source, TP-1 receiver, this rank's sharded receiver): one tiny Qwen3 as both models."""
    from kvt.dist.shard import tp_placement
    from kvt.models.base import Placement
    from tests.fixtures.tiny_models import build

    fx = build("qwen3", Path(root))
    cpu = Placement(devices=("cpu",))
    src, ref, sh = _adapter(fx.spec, cpu), _adapter(fx.spec, cpu, train=train), _adapter(fx.spec, tp_placement(),
                                                                                          train=train)
    assert ref.tp is None and sh.tp is not None
    return fx, src, ref, sh


def _cols(ref, sh) -> slice:  # noqa: ANN001
    """This rank's columns of a receiver slot (head-major)."""
    hd = ref.head_dim
    return slice(sh.tp.kv.start * hd, sh.tp.kv.stop * hd)


def _base_map(src, tgt):  # noqa: ANN001, ANN202
    """A random centered stage-1 map over 1-2 source layers per target layer (every target slot of ``tgt``)."""
    from kvt.maps.artifact import SlotLayerMap, SlotMap
    from kvt.models.base import input_order, routing

    g = torch.Generator().manual_seed(3)
    route = routing(type(src), type(tgt), src.cache, tgt.cache)
    n_src, layers = src.cache.n_layers, []
    for slot in tgt.cache.slots:
        if slot.name not in route:
            continue
        for t in slot.layers:
            centre = round(t * (n_src - 1) / max(1, tgt.cache.n_layers - 1))
            inputs = input_order(route[slot.name], tuple(sorted({centre, min(n_src - 1, centre + 1)})))
            d_in = sum(src.cache.slot(s).width for _, s in inputs)
            layers.append(SlotLayerMap(target_layer=t, target_slot=slot.name, inputs=inputs, heads=slot.heads,
                                       W=torch.randn(d_in, slot.width, generator=g) * (0.6 / d_in ** 0.5),
                                       x_mean=torch.randn(1, d_in, generator=g) * 0.1,
                                       y_mean=torch.randn(slot.width, generator=g) * 0.1))
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={"map_name": "tp"})


def _examples(n: int, seed: int, tag: str):  # noqa: ANN202
    from kvt.data.base import Example
    from tests.fixtures.tiny_models import N_SPECIAL, VOCAB

    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        p, c = 8 + 2 * i, 5 + i
        ids = torch.randint(N_SPECIAL, VOCAB, (p + c,), generator=g).tolist()
        out.append(Example(id=f"{tag}{i}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=None, group=f"{tag}{i}"))
    return tuple(out)


class _NoStop:
    def requested(self) -> str:
        return "none"


# ------------------------------------------------------------------------------------------------- stage 2
def _stage2(rank: int, root: str, tmp: str, kind: str) -> dict[str, float]:
    from kvt.config.schema import AttnMapTerm, FixedBest, KLTerm, LossConfig, LowRankAdapter, MlpAdapter, OptimConfig
    from kvt.maps.trainable import TrainableMap
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.loop import stage2_rules, train_loop
    from kvt.train.loss_terms import reduce_weights
    from kvt.train.parallel import GradSync, MainCheckpoint, full_numel, sliced_parts
    from kvt.train.teacher import TeacherCache

    _fx, src, ref, sh = _pair(root, train=True)
    base = _base_map(src, ref)
    cols = _cols(ref, sh)
    adapter = (MlpAdapter(hidden=3, activation="gelu_erf", init_std=0.05, train_means=True) if kind == "mlp" else
               LowRankAdapter(rank=2, init_std=0.05, alpha=None, train_means=True))
    overrides = {}
    if kind == "joint":   # context taps on k (frozen proj) + a wider MLP adapter on k, low-rank on v
        from dataclasses import replace

        from kvt.maps import taps
        from tests.stage2.test_joint_maps import tap

        g = torch.Generator().manual_seed(5)
        base = replace(base, layers=tuple(tap(lm, 3, g) if lm.target_slot == "k" else lm for lm in base.layers))
        taps.enable(src, *taps.of_map(base))
        overrides = {"k": MlpAdapter(hidden=5, activation="gelu_erf", init_std=0.05, train_means=True, depth=2)}
    loss = LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None),
                             "attn_map": AttnMapTerm(weight=0.5, layer_every=1)}, reduce="example_mean")
    train, held = _examples(4, seed=1, tag="t"), _examples(2, seed=2, tag="h")
    speed = Stage2Speed(recompute=False, src_cache_bytes=0)

    def maps() -> tuple[TrainableMap, TrainableMap]:
        """TP-1 and TP maps at the same non-zero start (B / V = 0 would leave the shared gradients at zero)."""
        torch.manual_seed(7)
        m1 = TrainableMap(base, adapter, ("k", "v"), device="cpu", overrides=overrides)
        torch.manual_seed(7)
        m2 = TrainableMap(base, adapter, ("k", "v"), device="cpu", tp=sh.tp, overrides=overrides)
        g, sliced = torch.Generator().manual_seed(11), sliced_parts(m1)
        with torch.no_grad():
            for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
                assert n1 == n2
                p1.add_(torch.randn(p1.shape, generator=g) * 0.1)
                p2.copy_(p1[..., cols] if n1.rsplit("__", 1)[-1] in sliced else p1)
        return m1, m2

    def objective(a) -> PairObjective:  # noqa: ANN001
        return PairObjective(src, a, TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=None), teacher_topk=None,
                             speed=speed, device="cpu", memo_train=True)

    def step_loss(obj: PairObjective, m: TrainableMap):  # noqa: ANN202
        def run(exs) -> torch.Tensor:  # noqa: ANN001
            total = torch.zeros(())
            for e, w in zip(exs, reduce_weights(loss.reduce, exs), strict=True):   # per-layer terms: one per forward
                v = obj.losses([e], m, loss)[0] * w
                v.backward()
                total += v.detach()
            return total
        return run

    errs: dict[str, float] = {}
    m1, m2 = maps()
    o1, o2 = objective(ref), objective(sh)
    l1, l2 = step_loss(o1, m1)(train[:2]), step_loss(o2, m2)(train[:2])
    errs["loss"] = _rel(l2, l1)
    sync = GradSync(m2, sh.tp)
    sync.reduce()
    sliced = sliced_parts(m1)

    def grads(tag: str) -> None:
        for (n, p1), (_n, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
            want = p1.grad[..., cols] if n.rsplit("__", 1)[-1] in sliced else p1.grad
            errs[f"{tag} {n}"] = _rel(p2.grad, want)

    grads("grad")
    norm1 = float(torch.nn.utils.clip_grad_norm_(list(m1.parameters()), 1e-3))     # a clip that acts
    errs["norm"] = abs(sync.clip(1e-3) - norm1) / norm1
    grads("clipped")
    errs["numel"] = float(full_numel(m2) != full_numel(m1))
    # three optimizer steps with held-out checks, then a resume of the finished run
    rules = stage2_rules()
    optim = OptimConfig(steps=3, eff_batch=2, lr=1e-3, schedule="cosine", warmup_steps=1, weight_decay=0.01,
                        grad_clip=1.0)
    m1, m2 = maps()
    ckpts = (Checkpoint("ref", {"run": 1}, root=Path(tmp) / f"ref{rank}"),
             MainCheckpoint(Checkpoint("tp", {"run": 1}, root=Path(tmp) / "tp")))
    got = []
    for m, obj, ck in ((m1, o1, ckpts[0]), (m2, o2, ckpts[1])):
        res = train_loop(m, train, optim=optim, every=1, stop=FixedBest(), rules=rules, step_loss=step_loss(obj, m),
                         heldout_kl=lambda obj=obj, m=m: obj.heldout_kl(held, m), ckpt=ck, ckpt_name="stage2",
                         stop_signal=_NoStop(), log=lambda s: None)
        m.load_state_dict(res.best_state)
        got.append((res, m.fold(gather=m.tp is not None)))
    (r1, f1), (r2, f2) = got
    errs["best_step"] = float(r1.best_step != r2.best_step)
    errs["curve"] = max(abs(a[1] - b[1]) / max(abs(a[1]), 1e-12) for a, b in zip(r1.curve, r2.curve, strict=True))
    for a, b in zip(f1.layers, f2.layers, strict=True):
        for k, t in a.tensors().items():
            errs[f"fold L{a.target_layer}{a.target_slot} {k}"] = _rel(b.tensors()[k], t) / LOOP_TOL * TOL
    again = train_loop(m2, train, optim=optim, every=1, stop=FixedBest(), rules=rules, step_loss=step_loss(o2, m2),
                       heldout_kl=lambda: o2.heldout_kl(held, m2), ckpt=ckpts[1], ckpt_name="stage2",
                       stop_signal=_NoStop(), log=lambda s: None)
    errs["resumed"] = float(again.stopped_at != optim.steps or again.best_step != r2.best_step)
    return errs


# ------------------------------------------------------------------------------------------------- capture
def _capture(rank: int, root: str, tmp: str) -> dict[str, float]:
    from kvt.config.schema import SpeedConfig
    from kvt.data.base import Doc, DocSet
    from kvt.dist import tp
    from kvt.models.base import feature_groups, routing
    from kvt.stats.capture import capture_moments, doc_slots, join_writes
    from kvt.store.checkpoint import Checkpoint

    fx, src, ref, sh = _pair(root)
    errs: dict[str, float] = {}
    # capability hooks: the whole model's heads
    ids = fx.ids(20, seed=5)[None]
    qpos = torch.tensor([6, 13, 19])
    p1, p2 = ref.attention_probe(ids, [0, 1], qpos), sh.attention_probe(ids, [0, 1], qpos)
    for f in ("q", "k", "v", "o", "w_o"):
        for j, (a, b) in enumerate(zip(getattr(p1, f), getattr(p2, f), strict=True)):
            errs[f"probe {f}{j}"] = _rel(b, a)
    pos = torch.arange(12)[None]
    c1 = ref.forward(ids[:, :12], ref.new_cache(1), position_ids=pos).cache
    c2 = sh.forward(ids[:, :12], sh.new_cache(1), position_ids=pos).cache
    for j, (a, b) in enumerate(zip(ref.o_proj_inputs(ids[:, 12:15], c1, [0, 1]),
                                   sh.o_proj_inputs(ids[:, 12:15], c2, [0, 1]), strict=True)):
        errs[f"o_proj_inputs {j}"] = _rel(b, a)
    kw = {"query_every": 3, "min_gap": 4, "sinks": 1, "stride": 2, "query_block": 4}
    errs["attention_mass"] = _rel(sh.attention_mass(ids, **kw), ref.attention_mass(ids, **kw))
    s1, s2 = doc_slots(ref, ids, stride=2), doc_slots(sh, ids, stride=2)      # gathered whole-receiver slots
    for k in s1:
        for layer, (a, b) in enumerate(zip(s1[k], s2[k], strict=True)):
            errs[f"slots {k}{layer}"] = _rel(b, a)
    # moments of the whole receiver: TP 1, then sharded (source prefills split over the ranks)
    route = routing(type(src), type(ref), src.cache, ref.cache)
    groups = feature_groups(route, src.cache)
    docs = tuple(Doc(id=f"d{i}", ids=tuple(fx.ids(24, seed=10 + i).tolist()), family=None) for i in range(3))
    ds = DocSet(spec="tiny", train=docs, select=(), sha="tinydocs")
    speed = SpeedConfig(moments_device="cpu", moments_checkpoint_docs=2)
    logs: list[str] = []

    def moments(tgt, hot: Path, job: str):  # noqa: ANN001, ANN202
        os.environ["KVT_HOT"] = str(hot)
        m = capture_moments(src, tgt, ds, route, groups, stride=2, target_cov=True,
                            ckpt=Checkpoint(job, {"docs": ds.sha}, root=Path(tmp) / f"{job}{rank}"), speed=speed,
                            log=logs.append, save=None)
        join_writes()
        tp.agree_min(0)
        return m

    ref_m = moments(ref, Path(tmp) / f"hot-ref{rank}", "ref")
    logs.clear()
    split_m = moments(sh, Path(tmp) / "hot-tp", "tp-split")
    scale = TOL / MOMENT_TOL
    for name, g in ref_m.groups.items():
        h = split_m.groups[name]
        errs[f"tp {name} G"], errs[f"tp {name} xs"] = _rel(h.G, g.G) * scale, _rel(h.xs, g.xs) * scale
        for part in ("C", "ys", "yy_diag", "yy_block"):
            for s, t in getattr(g, part).items():
                errs[f"tp {name} {part}.{s}"] = _rel(getattr(h, part)[s], t) * scale
    errs["tp source split"] = float(not any("prefills split" in line for line in logs))
    # the split source prefills (Lookup.slots_split) give bitwise the moments of every rank prefilling every doc
    os.environ["KVT_TP_SPLIT_SOURCE"] = "0"
    try:
        own = moments(sh, Path(tmp) / "hot-own", "tp-own")
    finally:
        del os.environ["KVT_TP_SPLIT_SOURCE"]
    for name, g in own.groups.items():
        h = split_m.groups[name]
        same = torch.equal(h.G, g.G) and torch.equal(h.xs, g.xs) and all(
            torch.equal(getattr(h, part)[s], t) for part in ("C", "ys", "yy_diag", "yy_block")
            for s, t in getattr(g, part).items())
        errs[f"split {name} bitwise"] = float(not same)
    return errs


def _heldout(rank: int, root: str, tmp: str) -> dict[str, float]:
    """The stage-1 held-out pass (``kvt.methods.nrmse.heldout_pass``: NRMSE + the k rule's boundary NLL) of FIXED
    maps on a head-sharded receiver vs TP 1 (round 3 breaker: rwridge select_k picked another k at TP 2)."""
    import dataclasses
    from types import SimpleNamespace

    from kvt.data.base import Doc, DocSet
    from kvt.methods.nrmse import heldout_pass
    from kvt.stats.capture import join_writes
    from kvt.store.checkpoint import Checkpoint

    fx, src, ref, sh = _pair(root)
    base = _base_map(src, ref)
    maps = {"a": base, "b": dataclasses.replace(base, layers=tuple(dataclasses.replace(lm, W=lm.W * 2.5)
                                                                   for lm in base.layers))}
    docs = tuple(Doc(id=f"s{i}", ids=tuple(fx.ids(18 + 3 * i, seed=40 + i).tolist()), family=None) for i in range(3))
    ds = DocSet(spec="tiny", train=(), select=docs, sha="tinysel")
    errs: dict[str, float] = {}

    def run(tgt, tag: str):  # noqa: ANN001, ANN202
        os.environ["KVT_HOT"] = str(Path(tmp) / f"hot-{tag}{rank if tgt is ref else ''}")
        ctx = SimpleNamespace(docs=lambda: ds, models=lambda: (src, tgt), log=lambda m: None,
                              ckpt=Checkpoint(f"ho-{tag}", {"d": 1}, root=Path(tmp) / f"ck-{tag}{rank}"))
        got = heldout_pass(maps, ctx, tag="t", nll=True)   # type: ignore[arg-type]
        join_writes()
        return got

    want, got = run(ref, "ref"), run(sh, "tp")
    for k in maps:
        a, b = want[k], got[k]
        errs[f"{k} invalid"] = float(a.invalid is not None or a.invalid != b.invalid or len(a.nlls) != len(docs))
        errs[f"{k} nll"] = _rel(torch.tensor(b.nlls), torch.tensor(a.nlls))
        for s, (e, r) in a.sums.items():
            errs[f"{k} nrmse {s}"] = abs((b.sums[s][0] / b.sums[s][1]) ** 0.5 - (e / r) ** 0.5) / (e / r) ** 0.5
    return errs


# ------------------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("world", [2, 4])
def test_heldout_pass_tp_equals_tp1(tiny_root: Path, tmp_path: Path, world: int) -> None:
    _check(spawn(_heldout, world, "gloo", str(tiny_root), str(tmp_path), threads=8 // world))


def _check(results: list[dict[str, float]]) -> None:
    for rank, errs in enumerate(results):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"


@pytest.mark.parametrize("kind", ["lowrank", "mlp", "joint"])
def test_stage2_tp2_equals_tp1(tiny_root: Path, tmp_path: Path, kind: str) -> None:
    _check(spawn(_stage2, 2, "gloo", str(tiny_root), str(tmp_path), kind, threads=4))


def test_stage2_tp4_replicated_kv_heads(tiny_root: Path, tmp_path: Path) -> None:
    """4 ranks on 2 KV heads: a head's sliced gradients are summed over its two ranks."""
    _check(spawn(_stage2, 4, "gloo", str(tiny_root), str(tmp_path), "lowrank", threads=2))


@pytest.mark.parametrize("world", [2, 4])
def test_capture_and_hooks_tp_equal_tp1(tiny_root: Path, tmp_path: Path, world: int) -> None:
    _check(spawn(_capture, world, "gloo", str(tiny_root), str(tmp_path), threads=8 // world))


def _agree_map(rank: int) -> tuple[str, str]:
    """Each rank solves a map differing in noise; :func:`~kvt.train.parallel.agree_map` gives rank 0's (digest equal,
    mlp residual included) on every rank."""
    from kvt.maps.artifact import MlpResidual, SlotLayerMap, SlotMap
    from kvt.train.parallel import agree_map

    g = torch.Generator().manual_seed(11 + rank)
    layers = tuple(SlotLayerMap(target_layer=t, target_slot="k", inputs=((t, "k"),), heads=2,
                                W=torch.randn(8, 4, generator=g).t().contiguous().t(),   # non-contiguous
                                x_mean=torch.randn(2, 8, generator=g), y_mean=None,
                                mlp=MlpResidual(up=torch.randn(8, 3, generator=g), b1=torch.randn(3, generator=g),
                                                down=torch.randn(3, 4, generator=g), activation="gelu_erf"))
                   for t in range(2))
    m = SlotMap(source={"name": "s"}, receiver={"name": "r"}, n_target_layers=2, layers=layers, meta={})
    return m.digest(), agree_map(m).digest()


def test_agree_map_broadcasts_rank0() -> None:
    (own0, got0), (own1, got1) = spawn(_agree_map, 2, "gloo", threads=2)
    assert own0 != own1 and got0 == got1 == own0


def _split_source(rank: int, root: str) -> dict[str, float]:
    """Stage-2 source prefills split over the ranks (``PairObjective.schedule``, replicated source): every pack's
    slots (one example per pack, then packs of two) are bitwise the rank's own prefill, stacked like it, and the
    held-out KLs and a training pack's loss equal the unsplit objective's; a window bounded by ``ahead_bytes``."""
    from dataclasses import replace

    from kvt.config.schema import KLTerm, LossConfig, LowRankAdapter
    from kvt.maps.trainable import TrainableMap
    from kvt.train.batching import PairObjective, Stage2Speed, _stack_base
    from kvt.train.teacher import TeacherCache

    _fx, src, _ref, sh = _pair(root)
    base = _base_map(src, _ref)
    held = _examples(5, seed=4, tag="s")
    plain = Stage2Speed(recompute=False, src_cache_bytes=0)
    split = replace(plain, source_bytes=1, ahead_bytes=1 << 40)

    def objective(speed: Stage2Speed) -> PairObjective:
        return PairObjective(src, sh, TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=None), teacher_topk=None,
                             speed=speed, device="cpu", memo_train=True)

    o1, o2 = objective(plain), objective(split)
    errs: dict[str, float] = {"split on": float(not o2.split_source), "plain off": float(o1.split_source)}
    for size in (1, 2):
        groups = [held[i:i + size] for i in range(0, len(held), size)]
        o2.schedule(groups)
        for j, g in enumerate(groups):
            want, got = o1._source_forward(g), o2.source(g, heldout=False)
            for name, per in want.items():
                for li, (a, b) in enumerate(zip(per, got[name], strict=True)):
                    errs[f"pack{size}.{j} {name}{li}"] = float(not torch.equal(a, b))
                errs[f"pack{size}.{j} {name} stacked"] = float((_stack_base(per) is None) != (_stack_base(got[name])
                                                                                                   is None))
        errs[f"pack{size} drained"] = float(bool(o2._ahead or o2._ready))
    m = TrainableMap(base, LowRankAdapter(rank=2, init_std=0.05, alpha=None, train_means=True), ("k", "v"),
                     device="cpu", tp=sh.tp)
    k1, k2 = o1.heldout_kls(held, m), o2.heldout_kls(held, m)
    errs["heldout kls"] = float(k1 != k2)
    loss = LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None)}, reduce="example_mean")
    o2.schedule([held[:1], held[1:2]])
    errs["loss"] = float(not torch.equal(o1.losses(held[:1], m, loss), o2.losses(held[:1], m, loss)))
    o3 = objective(replace(split, ahead_bytes=1))      # no room ahead: windows of one pack, every rank prefills
    o3.schedule([held[:1], held[1:2]])
    o3.source(held[:1], heldout=False)
    errs["window of one"] = float(len(o3._ahead) != 1 or bool(o3._ready))
    return errs


@pytest.mark.parametrize("world", [2, 4])
def test_split_source_prefill_equals_own(tiny_root: Path, world: int) -> None:
    _check(spawn(_split_source, world, "gloo", str(tiny_root), threads=8 // world))
