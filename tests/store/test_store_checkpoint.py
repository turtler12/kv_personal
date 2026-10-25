"""kvt.store.checkpoint: A/B alternation, atomic tensors + state, sidecar last, torn-slot fallback (incl. a writer
SIGKILLed mid-save), fields mismatch = clean start that keeps the old state."""

from __future__ import annotations

import json
import signal

import pytest
import torch
from _store_proc import spawn, wait_for

from kvt.store.checkpoint import SIDECAR, Checkpoint, hexf, unhexf

F = {"docs_sha": "abc", "stride": 16, "groups": ["k", "v"]}


def _ck(tmp_path, fields=F) -> Checkpoint:
    return Checkpoint("jk0123", fields, root=tmp_path / "resume" / "jk0123")


def _slot(tmp_path, name, slot):
    return tmp_path / "resume" / "jk0123" / name / slot


def _seq(tmp_path, name, slot):
    return json.loads((_slot(tmp_path, name, slot) / SIDECAR).read_text())["seq"]


def test_save_load_alternates(tmp_path):
    ck = _ck(tmp_path)
    assert ck.load("moments") is None and ck.names() == ()
    x = torch.randn(3, 4, dtype=torch.float64)
    ck.save("moments", {"G": x, "n": torch.tensor(7)}, {"docs_done": 20, "best": hexf(0.1), "t": (1, 2)})
    assert (_slot(tmp_path, "moments", "A") / SIDECAR).is_file()
    assert not _slot(tmp_path, "moments", "B").exists()
    ck.save("moments", {"G": x * 2}, {"docs_done": 40, "best": hexf(float("inf"))})
    assert _seq(tmp_path, "moments", "A") == 1 and _seq(tmp_path, "moments", "B") == 2
    ck.save("moments", {"G": x * 3}, {"docs_done": 60})
    assert _seq(tmp_path, "moments", "A") == 3
    # a fresh object (a restarted process) reads the newest
    t, s = _ck(tmp_path).load("moments")
    assert torch.equal(t["G"], x * 3) and s == {"docs_done": 60}
    t, s = _ck(tmp_path).load("moments") or (None, None)
    ck2 = _ck(tmp_path)
    ck2.save("moments", {"G": x * 4}, {"docs_done": 80})  # no cache: verifies slots, writes into B
    assert _seq(tmp_path, "moments", "B") == 4
    assert ck.names() == ("moments",)
    assert unhexf(hexf(0.1)) == 0.1


def test_state_roundtrip(tmp_path):
    ck = _ck(tmp_path)
    ck.save("s2", {}, {"step": 5, "best": hexf(float("inf")), "curve": [[0, 1.5]], "nan": float("nan")})
    t, s = ck.load("s2")
    assert t == {} and s["step"] == 5 and unhexf(s["best"]) == float("inf") and s["curve"] == [[0, 1.5]]
    assert s["nan"] != s["nan"]


@pytest.mark.parametrize("damage", ["sidecar_missing", "tensor_corrupt", "state_corrupt", "tensor_missing"])
def test_torn_newest_slot_falls_back(tmp_path, damage):
    ck = _ck(tmp_path)
    ck.save("x", {"w": torch.ones(8)}, {"step": 1})
    ck.save("x", {"w": torch.full((8,), 2.0)}, {"step": 2})
    b = _slot(tmp_path, "x", "B")
    if damage == "sidecar_missing":
        (b / SIDECAR).unlink()
    elif damage == "tensor_corrupt":
        raw = bytearray((b / "tensors.safetensors").read_bytes())
        raw[-1] ^= 0xFF
        (b / "tensors.safetensors").write_bytes(bytes(raw))
    elif damage == "state_corrupt":
        (b / "state.json").write_text('{"step": 3}')
    else:
        (b / "tensors.safetensors").unlink()
    t, s = _ck(tmp_path).load("x")
    assert s == {"step": 1} and torch.equal(t["w"], torch.ones(8))
    # the next save overwrites the torn slot, not the good one
    ck3 = _ck(tmp_path)
    ck3.save("x", {"w": torch.full((8,), 3.0)}, {"step": 3})
    assert _seq(tmp_path, "x", "B") > _seq(tmp_path, "x", "A") == 1
    assert _ck(tmp_path).load("x")[1] == {"step": 3}


def test_fields_mismatch_clean_start_keeps_old(tmp_path):
    old = _ck(tmp_path)
    old.save("x", {"w": torch.ones(2)}, {"step": 1})
    old.save("x", {"w": torch.ones(2) * 2}, {"step": 2})
    new = _ck(tmp_path, {**F, "stride": 1})
    assert new.load("x") is None  # clean start
    new.save("x", {"w": torch.zeros(2)}, {"step": 0})
    new.save("x", {"w": torch.zeros(2)}, {"step": 1})
    new.save("x", {"w": torch.zeros(2)}, {"step": 2})
    assert new.load("x")[1] == {"step": 2}
    stale = [p for p in (tmp_path / "resume" / "jk0123" / "x").iterdir() if p.name.startswith("stale-")]
    assert len(stale) == 1 and stale[0].name.endswith("-seq2")  # the old newest state is kept
    kept = json.loads((stale[0] / SIDECAR).read_text())
    assert kept["fields"]["stride"] == 16 and kept["seq"] == 2
    assert _ck(tmp_path).load("x") is None  # the old fields see no valid A/B slot now
    assert new.names() == ("x",)


def test_bad_names(tmp_path):
    ck = _ck(tmp_path)
    for bad in ("", "a/b", ".hidden", "stale-x"):
        with pytest.raises(ValueError):
            ck.save(bad, {}, {})
    with pytest.raises(ValueError):
        Checkpoint("a/b", F, root=tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        Checkpoint("ab", F)


def test_sigkill_mid_save_keeps_last_good_state(tmp_path):
    root = tmp_path / "resume" / "jk0123"
    proc = spawn(f"""
        import time, torch
        from pathlib import Path
        import kvt.store.checkpoint as ckmod
        from kvt.store import atomic
        ck = ckmod.Checkpoint("jk0123", {F!r}, root=Path({str(root)!r}))
        ck.save("stage2", {{"w": torch.ones(1000)}}, {{"step": 5}})
        real = atomic.save_safetensors_atomic
        def slow(path, tensors, metadata):
            with atomic.atomic_target(path) as tmp:
                tmp.write_bytes(b"partial")
                print("MID", flush=True)
                time.sleep(60)
        atomic.save_safetensors_atomic = slow
        ck.save("stage2", {{"w": torch.zeros(1000)}}, {{"step": 10}})
    """)
    wait_for(proc, "MID")
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGKILL
    t, s = _ck(tmp_path).load("stage2")
    assert s == {"step": 5} and torch.equal(t["w"], torch.ones(1000))
    assert not (root / "stage2" / "B" / SIDECAR).exists()
