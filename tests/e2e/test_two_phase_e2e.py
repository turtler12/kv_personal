"""The stats and fit step bodies of the CPU end-to-end tree with ``speed.two_phase = true`` (one model resident at a
time, slots via scratch) against the joint run: the same stats key with bitwise-equal moments, the same map run keys,
stage-1 bases and held-out NRMSE equal (stored receiver targets), the stage-2 curves equal to float noise; the scratch is
empty afterwards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.e2e import e2e_util as E
from tests.e2e.test_e2e_pipeline import _tree


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _run(tmp: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch, logs: list[str]) -> dict[str, object]:
    from kvt import paths
    from kvt.store.atomic import load_safetensors

    _, dag = _tree(tmp, tiny, monkeypatch)
    E.run_all(dag, logs, kinds=("weights", "answers", "stats", "fit"))
    out: dict[str, object] = {}
    for f in sorted(paths.hot("stats").glob("*/*/moments.safetensors")):
        out[f"stats:{f.parent.name}"] = load_safetensors(f)[0]
    for r in sorted(paths.hot("maps").glob("*/*/record.json")):
        out[f"map:{r.parent.name}"] = json.loads(r.read_text())
    out["scratch"] = sorted(str(p) for p in paths.scratch_dir().rglob("*.safetensors"))
    return out


def test_two_phase_steps_equal_joint(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    joint = _run(tmp_path / "a", tiny, monkeypatch, [])
    monkeypatch.setattr(E, "SPEED", replace(E.SPEED, two_phase=True))
    logs: list[str] = []
    two = _run(tmp_path / "b", tiny, monkeypatch, logs)
    assert joint.keys() == two.keys() and any(k.startswith("map:") for k in joint)
    assert any("two-phase stats" in s for s in logs) and any("two-phase fit" in s for s in logs)
    assert any("held-out docs ->" in s for s in logs)        # the stats step stores the held-out pass's targets
    assert two["scratch"] == []
    for k, a in joint.items():
        b = two[k]
        if k.startswith("stats:"):
            assert a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a), k   # type: ignore[union-attr]
        elif k.startswith("map:"):
            assert a["stats_key"] == b["stats_key"] and a["stage1"]["digest"] == b["stage1"]["digest"], k
            assert a["stage1"].get("nrmse") == b["stage1"].get("nrmse"), k
            ca, cb = a["stage2"]["curve"], b["stage2"]["curve"]
            assert [s for s, _ in ca] == [s for s, _ in cb]
            assert [x for _, x in cb] == pytest.approx([x for _, x in ca], rel=1e-4, abs=1e-6), k
