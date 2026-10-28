"""Two-phase steps on the tiny DeepSeek-V4 Flash -> Pro pair (CPU): the scratch store round-trips slots bitwise; the
stage-1 moments of receiver-alone targets + source-alone capture equal the joint capture's bit for bit, also after an
interrupted receiver phase and an interrupted source phase; stage-2 losses, gradients and held-out KLs through a
StoredSource equal the live source's (also via the held-out host tier, each item read once); the planner picks
two-phase only when the models fit apart, not together."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.load import load_model
from kvt.data.base import Example
from kvt.maps import tokfeat
from kvt.maps.stored import SlotStore, StoredSource, decode, doc_key, encode, example_key, receiver_rows
from kvt.maps.trainable import TrainableMap
from kvt.models.base import Placement, feature_groups, routing
from kvt.models.dsv4 import Dsv4Adapter
from kvt.models.placement import GB, Gpus, LayoutError, pair_step_layout, two_phase_layout
from kvt.stats import capture
from kvt.stats.capture import capture_moments, fed_slots, store_targets, target_store
from kvt.store.checkpoint import Checkpoint
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.teacher import TeacherCache
from tests.fixtures.tiny_models import TinyModel, build
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import SPEED, docset
from tests.stage2.conftest import distill_cfg, loss_cfg

CPU = Placement(devices=("cpu",))


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: build(n, root) for n in ("dsv4_flash", "dsv4_pro")}


@pytest.fixture
def pair(fx):  # noqa: ANN001, ANN201
    flash, pro = (Dsv4Adapter.load(fx[n].spec, CPU) for n in ("dsv4_flash", "dsv4_pro"))
    tokfeat.enable(flash, tc.KIND)
    return flash, pro


# ------------------------------------------------------------------------------------------------- store
def test_store_round_trip_is_bitwise(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(1, 12, 5, generator=g).to(torch.bfloat16)
    b = torch.randn(1, 3, 5, generator=g).repeat_interleave(4, dim=1)        # block rows: 3 runs of 4
    b[0, 4, 0] = -0.0
    b[0, 5, 0] = 0.0                                                         # equal values, other bits: two runs
    slots = {"swa": [a, None, a.clone()], "blk": [None, b, b.clone()], "x": [torch.randn(2, 3, generator=g)]}
    tensors, layout = encode(slots)
    assert tensors["blk.1"].shape[1] < 12 and "swa.0.runs" not in tensors
    got = decode(tensors, layout, "cpu")
    for s, per in slots.items():
        for x, y in zip(per, got[s], strict=True):
            assert (x is None) == (y is None)
            if x is not None:
                assert x.dtype == y.dtype and torch.equal(x.view(-1).view(torch.uint8) if x.dtype == torch.bfloat16
                                                          else x, y.view(-1).view(torch.uint8)
                                                          if y.dtype == torch.bfloat16 else y)
    assert torch.signbit(got["blk"][1][0, 4, 0]) and not torch.signbit(got["blk"][1][0, 5, 0])
    tail = decode(*encode(slots, {"swa": 4}), "cpu")["swa"][0]                # unread leading rows read back as zeros
    assert torch.equal(tail[:, 8:], a[:, 8:]) and not tail[:, :8].any()
    store = SlotStore(tmp_path, "t", {"k": 1})
    store.open()
    store.put("a", slots, tokens=12)
    assert store.has("a") and torch.equal(store.get("a")["blk"][2], b)
    assert SlotStore(tmp_path, "t", {"k": 2}).dir != store.dir                # another identity, another directory
    a_ids, b_ids = (0, 5, 7, 9), (0, 5, 7, 8)       # held-out docs by content: another doc set never reads them
    assert doc_key(a_ids, 2) == doc_key(list(a_ids), 2) != doc_key(b_ids, 2) != doc_key(b_ids, 4)
    store.put(doc_key(a_ids, 2), {"swa": [a[:, :2]]}, tokens=4)
    src = StoredSource(None, None, store, dtype=torch.bfloat16, device="cpu", own_bytes=0, tokens=None, table=None)
    assert torch.equal(next(src.lookup(2).pieces(a_ids))["swa"][0], a[:, :2])
    with pytest.raises(KeyError, match="not precomputed"):
        next(src.lookup(2).pieces(b_ids))
    store.check_room(10 ** 6, "test")
    with pytest.raises(RuntimeError, match="scratch_dir"):
        store.check_room(10 ** 15, "test")


# ------------------------------------------------------------------------------------------------- stage 1
def _setup(src: Dsv4Adapter, tgt: Dsv4Adapter):  # noqa: ANN202
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    groups = tokfeat.with_tokens(feature_groups(route, src.cache), tc.KIND, int(tc.emb_of(src).shape[1]))
    return route, groups, docset(5, 0, lengths=(40, 37, 44, 44), vocab=97)


def _tensors(m) -> dict[str, torch.Tensor]:  # noqa: ANN001
    out = {}
    for name, g in m.groups.items():
        out[f"{name}.G"], out[f"{name}.xs"] = g.G, g.xs
        for s in g.C:
            out[f"{name}.C.{s}"], out[f"{name}.ys.{s}"], out[f"{name}.yy.{s}"] = g.C[s], g.ys[s], g.yy_diag[s]
    return out


def _two_phase(src, tgt, route, groups, docs, root: Path):  # noqa: ANN001, ANN202
    store = target_store(root / "scratch", tgt, docs, route, groups, stride=2)
    store_targets(tgt, docs, store, fed_slots(route, groups), stride=2, start=0, speed=SPEED, log=lambda s: None)
    return store, capture_moments(src, None, docs, route, groups, stride=2, target_cov=False,
                                  ckpt=Checkpoint("two", {"t": 1}, root=root / "mom2"), speed=SPEED,
                                  log=lambda s: None, targets=store, tgt_cache=tgt.cache)


def test_two_phase_moments_equal_joint_bitwise(pair, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = pair
    route, groups, docs = _setup(src, tgt)
    joint = capture_moments(src, tgt, docs, route, groups, stride=2, target_cov=False,
                            ckpt=Checkpoint("joint", {"t": 1}, root=tmp_path / "mom"), speed=SPEED, log=lambda s: None)
    store, two = _two_phase(src, tgt, route, groups, docs, tmp_path)
    assert {k for k in store.get("doc-0")} == fed_slots(route, groups)
    a, b = _tensors(joint), _tensors(two)
    assert a.keys() == b.keys() and two.n_docs == joint.n_docs
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert {g: m.n for g, m in two.groups.items()} == {g: m.n for g, m in joint.groups.items()}


def test_two_phase_resumes_per_doc(pair, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    src, tgt = pair
    route, groups, docs = _setup(src, tgt)
    _, ref = _two_phase(src, tgt, route, groups, docs, tmp_path / "ref")
    root = tmp_path / "run"
    real_put, prefills = SlotStore.put, []

    def failing_put(self, key, slots, **kw):  # noqa: ANN001, ANN003, ANN202
        if key == "doc-3":
            raise KeyboardInterrupt("killed in the receiver phase")
        return real_put(self, key, slots, **kw)

    monkeypatch.setattr(SlotStore, "put", failing_put)
    with pytest.raises(KeyboardInterrupt):
        _two_phase(src, tgt, route, groups, docs, root)
    monkeypatch.setattr(SlotStore, "put", real_put)
    real_slots = capture.Lookup.slots
    monkeypatch.setattr(capture.Lookup, "slots", lambda self, ds: prefills.extend(d.id for d in ds) or
                        real_slots(self, ds))
    real_add, adds = capture.MomentAccumulator.add, {"n": 0}

    def failing_add(self, s, t):  # noqa: ANN001, ANN202
        adds["n"] += 1
        if adds["n"] == 4:            # after the checkpoint of docs 0, 1 (moments_checkpoint_docs = 2)
            raise KeyboardInterrupt("killed in the source phase")
        return real_add(self, s, t)

    monkeypatch.setattr(capture.MomentAccumulator, "add", failing_add)
    with pytest.raises(KeyboardInterrupt):
        _two_phase(src, tgt, route, groups, docs, root)
    receiver_docs = [d for d in prefills if not d.startswith("src")]
    monkeypatch.setattr(capture.MomentAccumulator, "add", real_add)
    capture.join_writes()
    prefills.clear()
    _, got = _two_phase(src, tgt, route, groups, docs, root)
    assert receiver_docs[:2] == ["t3", "t4"]          # the receiver phase redid only the docs it had not stored
    assert len(prefills) == 3                         # resumed source phase: docs 2, 3, 4 (the receiver: none)
    a, b = _tensors(ref), _tensors(got)
    for k in a:
        assert torch.equal(a[k], b[k]), k


# ------------------------------------------------------------------------------------------------- stage 2
def _examples() -> list[Example]:
    g = torch.Generator().manual_seed(3)
    out = []
    for i, (p, c) in enumerate(((33, 5), (21, 4), (40, 6))):
        ids = [0, *torch.randint(4, 90, (p + c - 1,), generator=g).tolist()]
        out.append(Example(id=f"e{i}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=None, group=f"d{i}",
                           head=2 if i == 1 else 0))
    return out


def test_stage2_with_stored_source_equals_live(pair, tmp_path: Path) -> None:  # noqa: ANN001
    from kvt.fit import read_stored_source, source_item, write_source_meta
    from tests.models_dsv4.test_dsv4 import _stage1

    src, tgt = pair
    base, _ = _stage1(src, tgt, tmp_path)
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    exs = _examples()
    store = SlotStore(tmp_path / "scratch", "fit-source", {"t": 1})
    store.open()
    write_source_meta(store, src)
    for e in exs:
        n = len(e.source_ids)
        store.put(example_key(e.source_ids), source_item(src, e.source_ids, None), tokens=n,
                  keep=receiver_rows(route, tgt.slot_rows, n))
    stored = read_stored_source(store, src.spec, src.cache, tc.KIND).on(tgt.input_device)
    assert isinstance(stored, StoredSource) and stored.dtype == src.dtype
    swa = store.get(example_key(exs[2].source_ids))["swa"][3]
    assert not swa[:, : 40 - tgt.lay.keep].any()      # rows the receiver never reads are not stored

    trainable = [s.name for s in tgt.cache.mapped_slots if s.trainable]
    cfg = loss_cfg()
    speed = Stage2Speed(recompute=False, src_cache_bytes=0)
    out = []
    for source in (src, stored):
        torch.manual_seed(0)
        tm = TrainableMap(base, distill_cfg().adapter, trainable)
        with torch.no_grad():
            for p in tm.parameters():
                p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(9)) * 0.05)
        obj = PairObjective(source, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None,
                            speed=speed, device="cpu", memo_train=True)
        with tgt.grad_context():
            losses = [obj.losses([e], tm, cfg) for e in exs]
            sum(x.sum() for x in losses).backward()
        grads = {k: p.grad.clone() for k, p in tm.named_parameters()}
        out.append((torch.cat(losses).detach(), grads, obj.heldout_kls(exs, tm)))
    (l0, g0, k0), (l1, g1, k1) = out
    assert torch.equal(l0, l1), (l0, l1)
    assert g0.keys() == g1.keys() and all(torch.equal(g0[k], g1[k]) for k in g0)
    assert k0 == k1


def _tm(base, trainable, seed: int) -> TrainableMap:  # noqa: ANN001
    torch.manual_seed(0)
    tm = TrainableMap(base, distill_cfg().adapter, trainable)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(seed)) * 0.05)
    return tm


def test_heldout_host_tier_reads_once_and_is_exact(pair, tmp_path: Path) -> None:  # noqa: ANN001
    from kvt.config.schema import SpeedConfig
    from kvt.fit import read_stored_source, source_item, write_source_meta
    from kvt.train.batching import resolve_speed
    from tests.models_dsv4.test_dsv4 import _stage1

    src, tgt = pair
    base, _ = _stage1(src, tgt, tmp_path)
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    exs = _examples()
    exs.insert(1, Example(id="e0b", prefix=exs[0].prefix, cont=exs[2].cont[:3], thinking=None, group="d0"))  # shared
    store = SlotStore(tmp_path / "scratch", "fit-source", {"t": 1})
    store.open()
    write_source_meta(store, src)
    prefixes = list(dict.fromkeys(e.source_ids for e in exs))
    for ids in prefixes:
        store.put(example_key(ids), source_item(src, ids, None), tokens=len(ids),
                  keep=receiver_rows(route, tgt.slot_rows, len(ids)))
    trainable = [s.name for s in tgt.cache.mapped_slots if s.trainable]
    maps = [_tm(base, trainable, 9), _tm(base, trainable, 11)]          # two checks; only the map changes
    live = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None,
                         speed=Stage2Speed(recompute=False, src_cache_bytes=0), device="cpu", memo_train=True)
    ref = [live.heldout_kls(exs, tm) for tm in maps]
    runs = {}
    for name, hold in (("off", 0), ("on", 1 << 30)):
        own = SlotStore(tmp_path / "scratch", "fit-source", {"t": 1})       # fresh counters, the same items
        stored = read_stored_source(own, src.spec, src.cache, tc.KIND).on(tgt.input_device)
        memo = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "memo")   # disk tier only, as on the pod
        obj = PairObjective(stored, tgt, memo, teacher_topk=None, device="cpu", memo_train=True,
                            speed=Stage2Speed(recompute=False, src_cache_bytes=0, held_src_bytes=hold,
                                              held_teacher_bytes=hold))
        kls, reads, memo_gets = [], [], []
        for tm in maps:
            kls.append(obj.heldout_kls(exs, tm))
            reads.append(own.reads)
            memo_gets.append(memo.hits + memo.disk_hits + memo.misses)
        runs[name] = (kls, reads, memo_gets)
        assert set(obj.check_s) == {"teacher", "source", "map", "forward", "kl", "total"}
    for name, (kls, _, _) in runs.items():
        for got, want in zip(kls, ref, strict=True):
            assert torch.allclose(torch.tensor(got), torch.tensor(want), rtol=0, atol=1e-6), (name, got, want)
    assert ref[0] != ref[1]                                              # the second map is another map
    assert runs["off"][1] == [len(exs), 2 * len(exs)]                    # every check re-reads every item
    assert runs["on"][1] == [len(prefixes), len(prefixes)]               # each distinct prefix read once
    assert runs["on"][2][0] == len(exs) and runs["on"][2][1] == len(exs)    # check 2: no teacher memo lookups
    assert runs["off"][2][1] == 2 * len(exs)

    auto = resolve_speed(SpeedConfig(recompute=False), src=stored, tgt=tgt, train=[], heldout=exs, device="cpu",
                         free=10 ** 10)
    assert auto.held_src_bytes == sum(store.item_bytes(example_key(p)) for p in prefixes)
    assert auto.held_teacher_bytes == 0                                  # the memory memo holds every row
    off = resolve_speed(SpeedConfig(recompute=False, heldout_host_gb=0.0), src=stored, tgt=tgt, train=[],
                        heldout=exs, device="cpu", free=10 ** 10)
    assert off.held_src_bytes == off.held_teacher_bytes == 0
    assert resolve_speed(SpeedConfig(recompute=False), src=src, tgt=tgt, train=[], heldout=exs, device="cpu",
                         free=10 ** 10).held_src_bytes == 0               # a live source: nothing stored


# ------------------------------------------------------------------------------------------------- planner
@pytest.mark.parametrize("pinned", [True, "auto"])
def test_planner_two_phase_when_only_apart_fits(pinned: object) -> None:
    flash, pro = load_model("deepseek-v4-flash"), load_model("deepseek-v4-pro")
    gpus = Gpus(4, int(269 * GB))
    for train in ("capture", True):
        lay = pair_step_layout(flash, pro, gpus, 32768, train=train, two_phase=pinned)   # type: ignore[arg-type]
        assert lay.two_phase and lay.tp == 4 and lay.gpus == 4 and "TWO-PHASE" in str(lay)
        assert lay.source == lay.receiver == (0, 1, 2, 3)
    with pytest.raises(LayoutError):                     # the joint capture does not fit
        pair_step_layout(flash, pro, gpus, 32768, train="capture", two_phase=False)
    small = Gpus(4, int(80 * GB))
    with pytest.raises(LayoutError):                     # Pro alone does not fit 4 x 80 GB
        two_phase_layout(flash, pro, small, 32768, train=True)
    joint = pair_step_layout(flash, flash, gpus, 8192, train=True, two_phase="auto")   # fits together: joint
    assert not joint.two_phase
