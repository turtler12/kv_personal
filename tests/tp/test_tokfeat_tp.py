"""Token features under tensor parallelism (CPU, gloo, spawned ranks; ``kvt.maps.tokfeat``): stage 2's split source
prefill (each rank prefills one pack of a window and broadcasts its slots, ``kvt.train.batching._broadcast_slots``)
gives every rank the token-feature slot of every pack bitwise equal to its own prefill's, for ``embed_t_tm1`` and the
window ``embed_win`` (packed sources: the window resets at each sequence)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_tokfeat")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_tokfeat")
    build("qwen3", root)
    return root


def _split_tokens(rank: int, root: str, kind: str) -> dict[str, float]:
    from kvt.maps import tokfeat
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.teacher import TeacherCache
    from tests.tp.test_train_capture import _examples, _pair

    _fx, src, _ref, sh = _pair(root)
    tokfeat.enable(src, kind)
    slot = tokfeat.KINDS[kind]
    emb = tokfeat.table(src).detach()
    held = _examples(5, seed=4, tag="s")
    plain = Stage2Speed(recompute=False, src_cache_bytes=0)
    split = replace(plain, source_bytes=1, ahead_bytes=1 << 40)

    def objective(speed: Stage2Speed) -> PairObjective:
        return PairObjective(src, sh, TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=None), teacher_topk=None,
                             speed=speed, device="cpu", memo_train=True)

    o1, o2 = objective(plain), objective(split)
    errs: dict[str, float] = {"split on": float(not o2.split_source)}
    for size in (1, 2):
        groups = [held[i:i + size] for i in range(0, len(held), size)]
        o2.schedule(groups)
        for j, g in enumerate(groups):
            want, got = o1._source_forward(g), o2.source(g, heldout=False)
            errs[f"pack{size}.{j} slot"] = float(slot not in got)
            for name, per in want.items():
                for li, (a, b) in enumerate(zip(per, got[name], strict=True)):
                    errs[f"pack{size}.{j} {name}{li}"] = float(not (a is None and b is None or torch.equal(a, b)))
            ref = torch.cat([tokfeat.features(emb, torch.tensor([e.source_ids]), torch.arange(len(e.source_ids)),
                                              kind=kind)[0] for e in g])
            errs[f"pack{size}.{j} values"] = float(not torch.equal(got[slot][0][0], ref))
    return errs


@pytest.mark.parametrize("kind", ["embed_t_tm1", "embed_win"])
def test_split_source_token_features_equal_own(tiny_root: Path, kind: str) -> None:
    for rank, errs in enumerate(spawn(_split_tokens, 2, "gloo", str(tiny_root), kind, threads=4)):
        bad = {k: v for k, v in errs.items() if v != 0.0}
        assert not bad, f"rank {rank}: {bad}"
