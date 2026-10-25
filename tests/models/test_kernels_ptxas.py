"""``kvt.models.kernels.ensure_ptxas``: Triton gets a ptxas that knows the GPU's architecture (CPU, fake ptxas
scripts and a fake ``triton`` package; the B300 case: the bundled CUDA 12.8 ptxas has no ``sm_103a``)."""

from __future__ import annotations

import stat
import sys
import types
from pathlib import Path

import pytest
import torch

from kvt import paths
from kvt.models import kernels


def _ptxas(path: Path, archs: list[str]) -> str:
    """A fake ptxas whose ``--help`` lists ``archs`` as ``--gpu-name`` values, as the real one does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\ncat <<'EOF'\nAllowed values for this option:  " + ",".join(f"'{a}'" for a in archs)
                    + "\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A fake capability-10.3 GPU (B300) and a fake ``triton`` whose bundled ptxas knows up to ``sm_101a``."""
    cap = {"value": (10, 3)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap["value"])
    pkg = tmp_path / "triton"
    _ptxas(pkg / "backends" / "nvidia" / "bin" / "ptxas", ["sm_90a", "sm_100a", "sm_101a"])
    fake = types.ModuleType("triton")
    fake.__file__ = str(pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "triton", fake)
    monkeypatch.delenv(paths.ENV_TRITON_PTXAS, raising=False)
    monkeypatch.setattr(kernels, "_PTXAS", {})
    kernels.ptxas_knows.cache_clear()
    yield cap
    kernels.ptxas_knows.cache_clear()


def test_arch_names_as_triton() -> None:
    for cap, want in (((9, 0), "sm_90a"), ((10, 3), "sm_103a"), ((10, 0), "sm_100a"), ((8, 0), "sm_80")):
        orig = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda device=None, cap=cap: cap  # type: ignore[assignment]
        try:
            assert kernels.arch("cuda:0") == want
        finally:
            torch.cuda.get_device_capability = orig  # type: ignore[assignment]


def test_ptxas_knows_reads_help(tmp_path: Path) -> None:
    p = _ptxas(tmp_path / "ptxas", ["sm_100a", "sm_103a"])
    assert kernels.ptxas_knows(p, "sm_103a")
    assert not kernels.ptxas_knows(p, "sm_103")        # the whole value, not a prefix of another
    assert not kernels.ptxas_knows(p, "sm_120a")
    assert not kernels.ptxas_knows(str(tmp_path / "missing"), "sm_103a")


def test_b300_switches_to_a_ptxas_that_knows_it(gpu, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    old = _ptxas(tmp_path / "old" / "ptxas", ["sm_90a", "sm_100a"])
    new = _ptxas(tmp_path / "new" / "ptxas", ["sm_90a", "sm_100a", "sm_103a"])
    monkeypatch.setattr(kernels, "ptxas_candidates", lambda: [old, new])
    assert kernels.ensure_ptxas("cuda:0") == new
    assert paths.triton_ptxas() == new
    assert kernels.ensure_ptxas("cuda:1") == new        # once per architecture


def test_h200_keeps_the_bundled_ptxas(gpu, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gpu["value"] = (9, 0)
    new = _ptxas(tmp_path / "new" / "ptxas", ["sm_90a", "sm_103a"])
    monkeypatch.setattr(kernels, "ptxas_candidates", lambda: [new])
    assert kernels.ensure_ptxas("cuda:0") is None
    assert paths.triton_ptxas() is None


@pytest.mark.parametrize("mine_knows", [True, False])
def test_a_set_ptxas_is_never_overridden(gpu, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mine_knows: bool,
                                         caplog: pytest.LogCaptureFixture) -> None:
    mine = _ptxas(tmp_path / "mine" / "ptxas", ["sm_103a"] if mine_knows else ["sm_100a"])
    monkeypatch.setenv(paths.ENV_TRITON_PTXAS, mine)
    monkeypatch.setattr(kernels, "ptxas_candidates", lambda: [_ptxas(tmp_path / "new" / "ptxas", ["sm_103a"])])
    assert kernels.ensure_ptxas("cuda:0") is None
    assert paths.triton_ptxas() == mine
    assert ("kept as set" in caplog.text) is not mine_knows


def test_no_candidate_leaves_triton_alone(gpu, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                          caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(kernels, "ptxas_candidates", lambda: [_ptxas(tmp_path / "old" / "ptxas", ["sm_100a"])])
    assert kernels.ensure_ptxas("cuda:0") is None
    assert paths.triton_ptxas() is None
    assert "no ptxas knows sm_103a" in caplog.text


def test_cpu_device_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ENV_TRITON_PTXAS, raising=False)
    assert kernels.ensure_ptxas("cpu") is None
    assert paths.triton_ptxas() is None
