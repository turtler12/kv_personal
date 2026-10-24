"""Round-4 memory-portable stage-1 nu sweep: the candidate maps are scored in as many held-out passes as the device
room needs (:func:`kvt.methods.reldepth_ridge._map_room`), and solved maps go to the host as they are solved.

* one held-out pass per candidate map (room 0, the smallest GPU) gives the same table as one pass for all of them:
  maps, records, held-out sums, boundary NLLs, invalid reasons and digests equal (CPU: bitwise); intercept ``none``,
  two ``auto`` slots (four mixed maps per nu) and the MLA index ``auto``;
* a re-run resumes every finished group (no doc is scored again);
* ``_groups`` keeps the order, never exceeds the room and puts an oversized map alone; ``_map_room`` is the available
  memory less the pass's one-piece need over ``CAPTURE_SHARE``;
* on CUDA: ``_Spill`` copies equal the device tensors, written while the device keeps computing.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.methods import nrmse
from kvt.methods import reldepth_ridge as rr
from tests.stage1.stage1_helpers import context, docset, gqa_pair, mla_pair

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def _sweep(tmp: Path, family: str, intercept: dict, nus: tuple[int, ...], room: int | None,
           monkeypatch: pytest.MonkeyPatch) -> tuple[list[rr.NuResult], list[int]]:
    """The sweep with the device room forced to ``room`` (None = the real room), and the map count of each pass."""
    src, tgt = gqa_pair() if family == "gqa" else mla_pair()
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=nus[0], lam=0.01, center=False, intercept=intercept)
    passes: list[int] = []
    real = nrmse.heldout_pass

    def counted(maps, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        passes.append(len(maps))
        return real(maps, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(rr, "heldout_pass", counted)
        if room is not None:
            mp.setattr(rr, "_map_room", lambda ctx: room)
        got = rr.sweep(cfg, nus, context(src, tgt, docset(4, 2), tmp))
    return got, passes


@pytest.mark.parametrize(("family", "intercept", "nus", "n_maps"), [
    ("gqa", {"*": "none"}, (2, 1), 2),
    ("gqa", {"*": "auto"}, (1, 2), 8),                    # two auto slots: four mixed maps per nu
    ("mla", {"*": "none", "index": "auto"}, (1, 2, 3), 6),
])
def test_one_pass_per_map_equals_one_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str,
                                          intercept: dict, nus: tuple[int, ...], n_maps: int) -> None:
    one, p1 = _sweep(tmp_path / "one", family, intercept, nus, None, monkeypatch)
    split, p2 = _sweep(tmp_path / "split", family, intercept, nus, 0, monkeypatch)
    assert p1 == [n_maps] and p2 == [1] * n_maps
    for a, b in zip(one, split, strict=True):
        assert a.nu == b.nu and a.rec == b.rec
        assert [(lm.target_layer, lm.target_slot, lm.inputs) for lm in a.map.layers] == \
            [(lm.target_layer, lm.target_slot, lm.inputs) for lm in b.map.layers]
        for x, y in zip(a.map.layers, b.map.layers, strict=True):
            for t, u in zip(x.tensors().values(), y.tensors().values(), strict=True):
                assert t.device.type == "cpu" and torch.equal(t, u)
        assert (a.heldout.sums, a.heldout.nlls, a.heldout.invalid, a.heldout.digest) == \
            (b.heldout.sums, b.heldout.nlls, b.heldout.invalid, b.heldout.digest)


def test_rerun_resumes_every_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = nrmse._run
    monkeypatch.setattr(nrmse, "_run", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    first, _ = _sweep(tmp_path, "gqa", {"*": "none"}, (2, 1), 0, monkeypatch)
    assert len(calls) == 2
    again, _ = _sweep(tmp_path, "gqa", {"*": "none"}, (2, 1), 0, monkeypatch)
    assert len(calls) == 2                                          # both groups restored from their checkpoints
    assert [(r.heldout.sums, r.heldout.nlls) for r in again] == [(r.heldout.sums, r.heldout.nlls) for r in first]


def test_groups_keep_order_and_room() -> None:
    def fake(nbytes: int):  # noqa: ANN202 - a map whose tensors hold nbytes
        lm = type("L", (), {"tensors": lambda self: {"W": torch.empty(nbytes // 4)}})()
        return type("M", (), {"layers": (lm,)})()

    maps = {k: rr._nbytes(fake(b)) for k, b in zip("abcde", (40, 40, 100, 8, 8), strict=True)}   # name -> bytes
    got = rr._groups(maps, 90)                                      # type: ignore[arg-type]
    assert [list(g) for g in got] == [["a", "b"], ["c"], ["d", "e"]]
    assert [list(g) for g in rr._groups(maps, 10**9)] == [list("abcde")]     # type: ignore[arg-type]
    assert [list(g) for g in rr._groups(maps, 0)] == [[k] for k in "abcde"]  # type: ignore[arg-type]


def test_map_room_leaves_the_pass_one_piece(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 2)
    ctx = context(src, tgt, docs, tmp_path)
    monkeypatch.setattr(rr, "available_bytes", lambda dev: 10**9)
    L = max(len(d.ids) for d in docs.select)
    stride = rr.stage1_rules().docs.select_stride
    (kv_s, act_s), (kv_t, act_t) = src.capture_bytes(), tgt.capture_bytes()
    need = 2 * kv_s * L + kv_t * (2 * L + -(-L // stride)) + max(act_s, act_t) * L
    assert rr._map_room(ctx) == int(10**9 - need / rr.CAPTURE_SHARE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA side-stream copies")
def test_spill_copies_equal_device_tensors() -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(4096, 4096, device="cuda", generator=g)
    spill, want, got = rr._Spill(), [], []
    for _ in range(6):
        w = a @ a.T                                     # the next result is computed while earlier ones are copied
        want.append(w.cpu())
        got.append(spill(w))
        a = w / w.norm()
    assert spill(None) is None and spill(want[0]) is want[0]       # host tensors pass through
    spill.join()
    assert all(h.device.type == "cpu" and torch.equal(h, w) for h, w in zip(got, want, strict=True))
