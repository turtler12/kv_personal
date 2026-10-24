"""``kvt.fit.moments`` under tensor parallelism on a Gemma-4 pair (CPU, gloo, 2 spawned ranks; the tiny random
checkpoints of ``tests/models_gemma4/test_gemma4.py``: source ``e2b`` as ``gemma4_kv``, replicated; receiver ``31b``
head-sharded), ``moments_device = "cpu"`` (2026-10-24: a same-process E4B -> 31B fit held the gathered sums on EVERY
rank, 188 GB each, through its solves):

* each rank accumulates only its share of the sums (sharded over the ranks' hosts), and only rank 0 gets a gathered
  host copy back from the capture (``capture_moments(keep=False)``: the durable write);
* every rank then solves from the stats FILE: the returned moments are views of the private mapping
  (``kvt.store.atomic.map_bytes``) of the written file, no anonymous copy of the accumulators;
* those moments equal the replicated sums (``moments_shard = false``, the same sharded receiver, same slots) to float
  tolerance (vector sums bitwise) and TP 1's (the unsharded receiver in this process) to the bf16-feature tolerance;
* a second call loads the same file (bitwise).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.dist.launch import spawn

SHARD_TOL = 1e-9     # sharded vs replicated sums of the same features: float64 placement / blocking only
MOMENT_TOL = 1e-3    # vs TP 1: sums of bf16-rounded features (a flipped rounding is ~4e-3 of one feature)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def _rank(rank: int, root: str, tmp: str) -> dict[str, float]:
    import ctypes
    import os
    from types import SimpleNamespace

    os.environ["KVT_HOT"] = str(Path(tmp) / "hot")      # shared: rank 0 writes the stats file, every rank maps it
    from kvt import fit as F
    from kvt.config.keys import stats_key
    from kvt.config.load import load_globals
    from kvt.config.schema import SpeedConfig
    from kvt.data.base import Doc, DocSet
    from kvt.dist import tp
    from kvt.models.base import feature_groups, routing
    from kvt.stats import capture
    from kvt.stats.base import MOMENTS_SCHEME
    from kvt.stats.capture import doc_slots, join_writes
    from kvt.stats.moments import MomentAccumulator, moment_tensors
    from kvt.store import atomic
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import for_rank
    from tests.models_gemma4.test_gemma4 import _ids, _tp_adapters, tiny_kv_adapter

    src = tiny_kv_adapter(Path(root))
    ref, sh = _tp_adapters(Path(root), "31b")
    assert sh.tp is not None and ref.tp is None
    route = routing(type(src), type(ref), src.cache, ref.cache)
    groups = feature_groups(route, src.cache)
    docs = tuple(Doc(id=f"d{i}", ids=tuple(_ids(20 + 3 * i, 10 + i).tolist()), family=None) for i in range(3))
    ds = DocSet(spec="tiny", train=docs, select=(), sha="tinydocs")
    rules = load_globals()
    schemes = {"source": type(src).SLOT_SCHEME, "receiver": type(ref).SLOT_SCHEME}
    key = stats_key(source=src.spec, receiver=ref.spec, docs_sha=ds.sha, stride=2, context_len=26, groups=groups,
                    target_cov=False, scheme=MOMENTS_SCHEME, slot_schemes=schemes, rules=rules)
    fi = SimpleNamespace(   # what kvt.fit.moments reads of a FitInputs
        stats_key=key, tok_stats_keys=(), pair=SimpleNamespace(name="tiny-e2b__tiny-31b"),
        resume_jobs={"moments": (key, "moments-job")}, docs=ds, route=route, groups=groups, src=src.spec,
        tgt=ref.spec, schemes=schemes, ctx=SimpleNamespace(rules=rules), tgt_cache=ref.cache,
        method=SimpleNamespace(stage1=SimpleNamespace(kind="reldepth_ridge", docs=SimpleNamespace(
            stride=2, context_len=26, spec_str=lambda: "tiny"))))
    speed = SpeedConfig(moments_device="cpu", moments_checkpoint_docs=2)

    seen: dict[str, object] = {"held": [], "maps": []}
    real_cap, real_map = capture.capture_moments, atomic.map_bytes

    class Spy(MomentAccumulator):
        def __init__(self, *a, **k) -> None:  # noqa: ANN002, ANN003
            super().__init__(*a, **k)
            seen["held"].append((sum(8 * t.numel() for t in self.parts.values()), self.plan.nbytes()))  # type: ignore[union-attr]

    def cap(*a, **k):  # noqa: ANN002, ANN003, ANN202
        out = real_cap(*a, **k)
        seen["keep"], seen["returned"] = k.get("keep"), out is not None
        return out

    def mapped(p):  # noqa: ANN001, ANN202
        buf = real_map(p)
        seen["maps"].append((Path(p), buf))   # type: ignore[union-attr]
        return buf

    capture.MomentAccumulator, capture.capture_moments, atomic.map_bytes = Spy, cap, mapped   # type: ignore[misc]
    logs: list[str] = []
    m = F.moments(fi, lambda: (src, sh), speed=speed, log=logs.append)
    errs: dict[str, float] = {}
    mine, total = seen["held"][0]   # type: ignore[index]
    errs["holds only its share"] = float(not 0 < mine < total)
    errs["sharded log"] = float(not any("sharded over 2 ranks" in s for s in logs))
    errs["keep=False"] = float(seen["keep"] is not False)
    errs["gathered on rank 0 only"] = float(seen["returned"] != (rank == 0))
    path = F.paths.hot(F.paths.stats_moments_rel(fi.pair.name, key))
    (where, buf), = seen["maps"]   # type: ignore[misc]
    errs["mapped the stats file"] = float(where != path)
    lo = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    got = moment_tensors(m.groups)
    errs["views of the mapping"] = float(not all(lo <= t.data_ptr() < lo + len(buf) for t in got.values() if t.numel()))

    # the replicated sums of the same sharded receiver (its slots now from the slot cache: bitwise the same)
    rep = real_cap(src, sh, ds, route, groups, stride=2, target_cov=False,
                   ckpt=for_rank(Checkpoint("rep", {"f": 1}, root=Path(tmp) / f"rep{rank}")),
                   speed=SpeedConfig(moments_device="cpu", moments_shard=False, moments_checkpoint_docs=2),
                   log=lambda s: None)
    join_writes()
    for name, w in moment_tensors(rep.groups).items():
        exact = any(f".{f}" in name for f in ("xs", "ys.", "yy_diag."))
        errs[f"vs replicated {name}"] = float(not torch.equal(got[name], w)) if exact else _rel(got[name], w) / SHARD_TOL * 1e-6
    one = MomentAccumulator(groups, route, ref.cache, target_cov=False, device="cpu")   # TP 1 in this process
    for d in docs:
        ids = torch.tensor([list(d.ids)])
        one.add(doc_slots(src, ids, stride=2), doc_slots(ref, ids, stride=2))
    for name, w in moment_tensors(one.result(docs_sha=ds.sha, stride=2, n_docs=3).groups).items():
        errs[f"vs TP 1 {name}"] = _rel(got[name], w) / MOMENT_TOL * 1e-6
    again = moment_tensors(F.moments(fi, lambda: (src, sh), speed=speed, log=logs.append).groups)   # a load
    errs["reload bitwise"] = float(not all(torch.equal(again[k], v) for k, v in got.items()))
    tp.agree_min(0)
    return errs


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.models_gemma4.test_gemma4 import _model, _spec

    root = tmp_path_factory.mktemp("tiny_moments_ram")
    _spec(root, "e2b", kv=True)
    _spec(root, "31b")
    _model("31b").save_pretrained(str(root / "31b"))
    return root


def test_fit_moments_sharded_then_solved_from_the_mapped_file(tiny_root: Path, tmp_path: Path) -> None:
    for rank, errs in enumerate(spawn(_rank, 2, "gloo", str(tiny_root), str(tmp_path), threads=4)):
        bad = {k: v for k, v in errs.items() if not v <= 1e-6}
        assert not bad, f"rank {rank}: {bad}"
