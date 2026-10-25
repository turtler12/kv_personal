"""Tensor-parallel maps, captures and stage 2 on a Qwen3.5 receiver (``docs/TP.md``): every per-slot decision goes
through ``kvt.dist.shard_deltanet.slot_plan`` (attention ``k`` / ``v`` by KV head, DeltaNet ``q_pre`` / ``k_pre`` by
key head, ``v_pre`` / ``a`` / ``b`` by value head, ``h`` replicated), not through the attention plan's ``n_kv``.

CPU (gloo, spawned ranks; tiny random Qwen3.5 checkpoints of ``tests/tp/test_qwen35.py`` in fp32, the torch reference
delta-rule kernels), a Qwen3.5 -> Qwen3.5 pair (source 4 key / 4 value DeltaNet heads, receiver 2 / 4, 2 attention KV
heads); TP 2, and TP 4 (attention KV and DeltaNet key heads each over two ranks, value heads one per rank: a map with
both replicated and unreplicated slots). Each rank compares with the unsharded receiver in its own process:

* ``SlotMap.shard``: each layer map holds its slot's local head columns; the mapped receiver cache
  (``bridge.mapped_cache``) is the rank's columns of TP 1's slots; ``gather_heads`` rebuilds the whole map exactly;
* captures: ``stats.gather.full_cache`` is TP 1's CacheSpec, ``doc_slots`` (gathered) TP 1's slots, ``h`` unchanged;
* stage 2: ``TrainableMap(tp=plan)`` from the same start, one step's KL loss, every adapter gradient after
  ``GradSync.reduce`` (shared parameters whole; sliced = TP 1's columns, a replicated head's summed over its ranks),
  the global-norm clip, ``full_numel`` and ``fold(gather=True)``.

Tolerance 1e-5 relative; gradients ``GRAD_TOL`` (the delta-rule backward's fp32 noise floor, tests/tp/test_qwen35.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn
from tests.tp.test_qwen35 import _build, _ids, _rel, _spec

TOL = 1e-5
GRAD_TOL = 2e-4
SRC, TGT = "rep1", "rep2"


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_q35_maps")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tiny_tp_q35_maps")
    for name in (SRC, TGT):
        _build(root, name)
    return root


def _load(root: Path, name: str, place):  # noqa: ANN001, ANN202
    from kvt.models.qwen3_5 import Qwen35Adapter, load_text_model

    spec = _spec(root, name)
    model, dmap = load_text_model(spec, place, dtype=torch.float32)
    return Qwen35Adapter.from_model(spec, model, dmap, place)


def _cols(plan, name: str, head_dim: int) -> slice | None:  # noqa: ANN001
    from kvt.dist.shard_deltanet import slot_plan

    sub = slot_plan(plan, name)
    return None if sub is None else slice(sub.kv.start * head_dim, sub.kv.stop * head_dim)


def _base_map(src, tgt):  # noqa: ANN001, ANN202
    """A random centered stage-1 map: every mapped target slot of ``tgt`` from its routed source slots on the 1-2
    source layers that carry them nearest the target's relative depth (``h`` lives on DeltaNet layers only)."""
    from kvt.maps.artifact import SlotLayerMap, SlotMap
    from kvt.models.base import routing

    g = torch.Generator().manual_seed(3)
    route = routing(type(src), type(tgt), src.cache, tgt.cache)
    n_src, layers = src.cache.n_layers, []
    for slot in tgt.cache.slots:
        if slot.name not in route:
            continue
        for t in slot.layers:
            centre = t * (n_src - 1) / max(1, tgt.cache.n_layers - 1)
            inputs = []
            for name in route[slot.name]:
                have = sorted(src.cache.slot(name).layers, key=lambda j: (abs(j - centre), j))[:2]
                inputs += [(j, name) for j in sorted(have)]
            d_in = sum(src.cache.slot(s).width for _, s in inputs)
            layers.append(SlotLayerMap(target_layer=t, target_slot=slot.name, inputs=tuple(inputs), heads=slot.heads,
                                       W=torch.randn(d_in, slot.width, generator=g) * (0.6 / d_in ** 0.5),
                                       x_mean=torch.randn(1, d_in, generator=g) * 0.1,
                                       y_mean=torch.randn(slot.width, generator=g) * 0.1))
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={"map_name": "tp"})


def _worker(rank: int, root: str) -> dict[str, float]:
    from kvt.config.schema import KLTerm, LossConfig, LowRankAdapter
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.maps.artifact import gather_heads
    from kvt.maps.bridge import mapped_cache
    from kvt.maps.trainable import TrainableMap
    from kvt.models import gated_delta
    from kvt.models.base import Placement
    from kvt.stats.capture import doc_slots
    from kvt.stats.gather import full_cache
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.loss_terms import reduce_weights
    from kvt.train.parallel import GradSync, full_numel, sliced_parts
    from kvt.train.teacher import TeacherCache
    from tests.tp.test_train_capture import _examples

    errs: dict[str, float] = {}
    cpu = Placement(devices=("cpu",))
    with gated_delta.kernel("reference"):
        src, ref, sh = _load(Path(root), SRC, cpu), _load(Path(root), TGT, cpu), _load(Path(root), TGT, tp_placement())
        plan = sh.tp
        assert ref.tp is None and plan is not None and plan.world == tp.world
        whole = {s.name: s for s in ref.cache.slots}
        # captures: the whole receiver's CacheSpec and slots
        errs["full_cache"] = float(full_cache(sh) != ref.cache)
        ids = _ids(20, 5)[None]
        s1, s2 = doc_slots(ref, ids, stride=2), doc_slots(sh, ids, stride=2)
        for k in s1:
            for layer, (a, b) in enumerate(zip(s1[k], s2[k], strict=True)):
                if a is None:
                    errs[f"slots {k}{layer} none"] = float(b is not None)
                    continue
                errs[f"slots {k}{layer}"] = _rel(b, a)
        # the map: local head columns, the mapped cache, the gathered whole map
        base = _base_map(src, ref)
        local = base.shard(plan)
        for m, lm in zip(base.layers, local.layers, strict=True):
            cols = _cols(plan, m.target_slot, m.d_out // m.heads)
            want = m.W if cols is None else m.W[:, cols]
            errs[f"shard L{m.target_layer}.{m.target_slot}"] = _rel(lm.W, want)
        errs["shard idempotent"] = float(local.shard(plan) is not local)
        back = gather_heads(local, plan)
        errs["gather digest"] = float(back.digest() != base.digest())
        pos = torch.arange(16)
        with torch.no_grad():
            slots = src.to_slots(src.prefill(_ids(16, 7)[None], logits_to_keep=1).cache)
            c1 = mapped_cache(slots, base, ref, positions=pos, map_dtype=torch.float32, frozen=False)
            c2 = mapped_cache(slots, base, sh, positions=pos, map_dtype=torch.float32, frozen=False)
            t1, t2 = ref.to_slots(c1), sh.to_slots(c2)
        for k, per in t1.items():
            for layer, a in enumerate(per):
                if a is None or not whole[k].mapped:
                    continue
                cols = _cols(plan, k, whole[k].head_dim)
                errs[f"mapped {k}{layer}"] = _rel(t2[k][layer], a if cols is None else a[..., cols], a)
        # stage 2: one step's loss and gradients, the clip, the parameter count, the gathered fold
        adapter = LowRankAdapter(rank=2, init_std=0.05, alpha=None, train_means=True)
        slots_t = tuple(s.name for s in ref.cache.slots if s.mapped)
        loss = LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None)},
                          reduce="example_mean")
        torch.manual_seed(7)
        m1 = TrainableMap(base, adapter, slots_t, device="cpu")
        torch.manual_seed(7)
        m2 = TrainableMap(base, adapter, slots_t, device="cpu", tp=plan)
        g, sliced = torch.Generator().manual_seed(11), sliced_parts(m1)
        with torch.no_grad():
            for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
                assert n1 == n2
                p1.add_(torch.randn(p1.shape, generator=g) * 0.1)
                slot = n1.split("__")[1]
                cols = _cols(plan, slot, whole[slot].head_dim)
                p2.copy_(p1[..., cols] if n1.rsplit("__", 1)[-1] in sliced and cols is not None else p1)
        ref.train_mode = sh.train_mode = True
        speed = Stage2Speed(recompute=False, src_cache_bytes=0)
        exs = _examples(2, seed=1, tag="t")
        losses = []
        for a, m in ((ref, m1), (sh, m2)):
            obj = PairObjective(src, a, TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=None), teacher_topk=None,
                                speed=speed, device="cpu", memo_train=True)
            total = torch.zeros(())
            for e, w in zip(exs, reduce_weights(loss.reduce, exs), strict=True):
                v = obj.losses([e], m, loss)[0] * w
                v.backward()
                total += v.detach()
            losses.append(total)
        errs["loss"] = _rel(losses[1], losses[0])
        sync = GradSync(m2, plan)
        sync.reduce()
        for (n, p1), (_n, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
            slot = n.split("__")[1]
            cols = _cols(plan, slot, whole[slot].head_dim)
            want = p1.grad[..., cols] if n.rsplit("__", 1)[-1] in sliced and cols is not None else p1.grad
            errs[f"grad {n}"] = _rel(p2.grad, want, p1.grad) * TOL / GRAD_TOL
        norm1 = float(torch.nn.utils.clip_grad_norm_(list(m1.parameters()), 1e-3))
        errs["norm"] = abs(sync.clip(1e-3) - norm1) / norm1 * TOL / GRAD_TOL
        errs["numel"] = float(full_numel(m2) != full_numel(m1))
        f1, f2 = m1.fold(), m2.fold(gather=True)
        for a, b in zip(f1.layers, f2.layers, strict=True):
            for k, t in a.tensors().items():
                errs[f"fold L{a.target_layer}.{a.target_slot} {k}"] = _rel(b.tensors()[k], t)
    return errs


@pytest.mark.parametrize("world", [2, 4])
def test_qwen35_maps_capture_stage2(tiny_root: Path, world: int) -> None:
    for rank, errs in enumerate(spawn(_worker, world, "gloo", str(tiny_root), threads=8 // world)):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"
