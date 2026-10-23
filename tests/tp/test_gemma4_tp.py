"""Tensor-parallel Gemma-4 (``docs/TP.md``; ``kvt.models.gemma4.shard_gemma4_model``): query heads split once, KV heads
per layer type (sliding ``k_sw`` / ``v_sw`` by the sliding KV heads, full ``k_g`` by the full layers' KV heads, each
evenly or replicated when the world exceeds them), ``h`` replicated; every per-slot decision goes through
``kvt.dist.shard_deltanet.slot_plan`` (``Gemma4ShardPlan.slot_plan``).

CPU (gloo, spawned ranks), the tiny random fp32 checkpoints of ``tests/models_gemma4/test_gemma4.py``: source ``e2b``
(1 KV head, KV-shared layers, per-layer inputs) -> receiver ``31b`` (4 query heads; sliding 4 KV heads x 16, full 2 KV
heads x 32 with ``attention_k_eq_v``; window 8, so every sequence here crosses it). TP 2 (both KV head sets split) and
TP 4 (sliding KV heads one per rank, the full layers' 2 KV heads each replicated over two ranks: a map with both
replicated and unreplicated slots). Each rank compares with the unsharded receiver in its own process:

* model (TP 4 only; TP 2 is ``tests/models_gemma4/test_gemma4.py::test_tp2_equals_tp1``): logits, local and gathered
  slots, decode fills / steps, slot gradients through a frozen prefix;
* captures: ``stats.gather.full_cache`` is TP 1's CacheSpec, ``doc_slots`` (gathered) TP 1's slots;
* the map: ``SlotMap.shard`` holds each slot's local head columns, ``gather_heads`` rebuilds the whole map, the mapped
  receiver cache (``bridge.mapped_cache``, the derived k_eq_v value included) is the rank's columns of TP 1's;
* stage 2: ``TrainableMap(tp=plan)`` from the same start, one step's KL loss, every adapter gradient after
  ``GradSync.reduce`` (sliced = TP 1's columns, a replicated head's summed over its ranks), the global-norm clip,
  ``full_numel`` and ``fold(gather=True)``.

Tolerance 1e-5 relative; gradients ``GRAD_TOL`` (fp32 reduction-order noise through a soft-capped head).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.dist.launch import spawn
from tests.models_gemma4.test_gemma4 import _ids, _model, _rel, _spec, _tp_rank

TOL = 1e-5
GRAD_TOL = 2e-4
SRC, TGT = "e2b", "31b"


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_gemma4_maps")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tiny_tp_gemma4_maps")
    for name in (SRC, TGT):
        _spec(root, name)
        _model(name).save_pretrained(str(root / name))
    return root


def _load(root: Path, name: str, place):  # noqa: ANN001, ANN202
    from kvt.models.gemma4 import Gemma4Adapter, load_text_model

    spec = _spec(root, name)
    model, dmap = load_text_model(spec, place, dtype=torch.float32)
    return Gemma4Adapter.from_model(spec, model, dmap, place)


def _cols(plan, name: str, head_dim: int) -> slice | None:  # noqa: ANN001
    from kvt.dist.shard_deltanet import slot_plan

    sub = slot_plan(plan, name)
    return None if sub is None else slice(sub.kv.start * head_dim, sub.kv.stop * head_dim)


def _base_map(src, tgt):  # noqa: ANN001, ANN202
    """A random centered stage-1 map: every mapped receiver slot from the source's ``h`` on the 2 source layers
    nearest the target's relative depth."""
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


def _examples(n: int, seed: int):  # noqa: ANN202
    """Stage-2 examples whose prefixes cross the sliding window (W 8)."""
    from kvt.data.base import Example
    from tests.fixtures.tiny_models import N_SPECIAL, VOCAB

    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        p, c = 14 + 3 * i, 6 + i
        ids = torch.randint(N_SPECIAL, VOCAB, (p + c,), generator=g).tolist()
        out.append(Example(id=f"g{i}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=None, group=f"g{i}"))
    return tuple(out)


def _worker(rank: int, root: str) -> dict[str, float]:
    from kvt.config.schema import KLTerm, LossConfig, LowRankAdapter
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.maps.artifact import gather_heads
    from kvt.maps.bridge import mapped_cache
    from kvt.maps.trainable import TrainableMap
    from kvt.models.base import Placement
    from kvt.stats.capture import doc_slots
    from kvt.stats.gather import full_cache
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.loss_terms import reduce_weights
    from kvt.train.parallel import GradSync, full_numel, sliced_parts
    from kvt.train.teacher import TeacherCache

    errs: dict[str, float] = {}
    cpu = Placement(devices=("cpu",))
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
    # the map: local head columns, the gathered whole map, the mapped cache
    base = _base_map(src, ref)
    local = base.shard(plan)
    for m, lm in zip(base.layers, local.layers, strict=True):
        cols = _cols(plan, m.target_slot, m.d_out // m.heads)
        errs[f"shard L{m.target_layer}.{m.target_slot}"] = _rel(lm.W, m.W if cols is None else m.W[:, cols])
    errs["shard idempotent"] = float(local.shard(plan) is not local)
    errs["gather digest"] = float(gather_heads(local, plan).digest() != base.digest())
    pos = torch.arange(16)
    with torch.no_grad():
        slots = src.to_slots(src.prefill(_ids(16, 7)[None], logits_to_keep=1).cache)
        c1 = mapped_cache(slots, base, ref, positions=pos, map_dtype=torch.float32, frozen=False)
        c2 = mapped_cache(slots, base, sh, positions=pos, map_dtype=torch.float32, frozen=False)
        nxt, p_next = _ids(4, 8)[None], torch.arange(16, 20)[None]
        l1 = ref.forward(nxt, c1, position_ids=p_next, logits_to_keep=0).logits
        l2 = sh.forward(nxt, c2, position_ids=p_next, logits_to_keep=0).logits
    errs["mapped continuation logits"] = _rel(l2, l1)
    # stage 2: one step's loss and gradients, the clip, the parameter count, the gathered fold
    adapter = LowRankAdapter(rank=2, init_std=0.05, alpha=None, train_means=True)
    slots_t = tuple(s.name for s in ref.cache.slots if s.mapped)
    loss = LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None)}, reduce="example_mean")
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
    exs = _examples(2, seed=1)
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


def test_tp4_model_equals_tp1(tiny_root: Path) -> None:
    """TP 4: the 31b's full-layer KV heads replicated over two ranks each, the e2b's one KV head over all four."""
    for name in (SRC, TGT):
        for rank, errs in enumerate(spawn(_tp_rank, 4, "gloo", str(tiny_root), name, threads=2)):
            bad = {k: v for k, v in errs.items() if not v <= (GRAD_TOL if k.startswith("grad") else TOL)}
            assert not bad, f"{name} rank {rank}: {bad}"


@pytest.mark.parametrize("world", [2, 4])
def test_gemma4_maps_capture_stage2(tiny_root: Path, world: int) -> None:
    for rank, errs in enumerate(spawn(_worker, world, "gloo", str(tiny_root), threads=8 // world)):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, f"rank {rank}: {bad}"


def test_tp_dims() -> None:
    """``placement.tp_dims`` of the real configs' shapes: the 31B splits at 2 / 4 / 8 (full KV heads replicated at
    8), not at 3 / 64; the E2B (8 query heads, 1 KV head) at 2 / 4 / 8."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from kvt.models.placement import tp_dims

    big = Gemma4TextConfig(num_hidden_layers=60, layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 10,
                           hidden_size=5376, intermediate_size=21504, num_attention_heads=32, num_key_value_heads=16,
                           num_global_key_value_heads=4, head_dim=256, global_head_dim=512, attention_k_eq_v=True,
                           sliding_window=1024, vocab_size=262144, hidden_size_per_layer_input=0,
                           num_kv_shared_layers=0, tie_word_embeddings=True)
    d = tp_dims(big)
    assert [d.mode(n) for n in (2, 4, 8)] == ["heads"] * 3 and d.mode(3) is None and d.mode(64) is None
    assert d.kv_heads == 4 and d.kv_share(8) == 0.25
    assert abs(d.rank_bytes(61.39e9, 4) - (d.replicated_bytes + (61.39e9 - d.replicated_bytes) / 4)) < 1
    small = Gemma4TextConfig(num_hidden_layers=35, layer_types=(["sliding_attention"] * 4 + ["full_attention"]) * 7,
                             hidden_size=1536, intermediate_size=6144, num_attention_heads=8, num_key_value_heads=1,
                             num_global_key_value_heads=None, head_dim=256, global_head_dim=512,
                             attention_k_eq_v=False, sliding_window=512, vocab_size=262144,
                             vocab_size_per_layer_input=262144, hidden_size_per_layer_input=256,
                             num_kv_shared_layers=20, use_double_wide_mlp=True, tie_word_embeddings=True)
    e = tp_dims(small)
    assert [e.mode(n) for n in (2, 4, 8)] == ["heads"] * 3 and e.kv_heads == 1
    assert e.replicated_bytes > 2 * 262144 * 35 * 256     # the per-layer-input embedding is replicated
