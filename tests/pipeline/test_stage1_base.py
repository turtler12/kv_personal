"""The stage-1 base (``resume/<owner>/<job>/stage1_{map,record}``) is durable, and a fit that cannot restore it without
stats fails loudly and drops its record (so the runner re-plans the skipped stats)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kvt import paths
from kvt.store import sync

UNIT = "resume/s1key/job1"


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    hot, dur = tmp_path / "hot", tmp_path / "durable"
    hot.mkdir()
    dur.mkdir()
    monkeypatch.setenv(paths.ENV_HOT, str(hot))
    monkeypatch.setenv(paths.ENV_DURABLE, str(dur))
    return hot, dur


def test_stage1_base_is_durable_and_restored(roots: tuple[Path, Path], tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    hot, dur = roots
    for name in paths.STAGE1_BASE:
        assert paths.pushable(f"{UNIT}/{name}")
    assert not paths.pushable(f"{UNIT}/other.json") and not paths.pushable(f"{UNIT}/{paths.MOMENTS_CKPT}/A/x")
    (hot / UNIT).mkdir(parents=True)
    for name in paths.STAGE1_BASE:
        (hot / UNIT / name).write_bytes(name.encode())
    assert sorted(sync.push_report(resume=False).copied) == [f"{UNIT}/{n}" for n in sorted(paths.STAGE1_BASE)]
    assert sync.push_report().copied == []                             # a periodic push already copied the base
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    monkeypatch.setenv(paths.ENV_HOT, str(fresh))
    rep = sync.restore_report([UNIT])
    assert sorted(rep.copied) == [f"{UNIT}/{n}" for n in sorted(paths.STAGE1_BASE)]
    assert (fresh / UNIT / paths.STAGE1_BASE[1]).read_bytes() == paths.STAGE1_BASE[1].encode()


def _fi() -> SimpleNamespace:
    return SimpleNamespace(run_key="rk", name="m", pair=SimpleNamespace(name="p"), method=SimpleNamespace(stage2=None),
                           resume_jobs={"stage1": ("s1key", "job1")}, docs=SimpleNamespace(sha="d"),
                           stats_key="sk", tok_stats_keys=())


@pytest.mark.parametrize("record,base", [(b"{not json", None), (b'{"digest": "abc"}', None),
                                         (b'{"digest": "abc"}', b"not safetensors")])
def test_fit_without_base_or_stats_fails_and_drops_the_record(roots: tuple[Path, Path], record: bytes,
                                                              base: bytes | None) -> None:
    from kvt.config.schema import SpeedConfig
    from kvt.fit import BASE_MAP, BASE_RECORD, fit

    hot, _ = roots
    (hot / UNIT).mkdir(parents=True)
    (hot / UNIT / BASE_RECORD).write_bytes(record)
    if base is not None:
        (hot / UNIT / BASE_MAP).write_bytes(base)
    logs: list[str] = []
    with pytest.raises(RuntimeError, match="no usable stage-1 base"):
        fit(_fi(), speed=SpeedConfig(), stop=None, log=logs.append, devices=("cpu",))  # type: ignore[arg-type]
    assert not (hot / UNIT / BASE_RECORD).exists()


def test_fit_without_a_base_record_captures_its_own_moments(roots: tuple[Path, Path],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """No stage-1 record ever written: the fit goes on to stage 1 (and captures the moments) as without the skip."""
    from kvt import fit as fit_mod
    from kvt.config.schema import SpeedConfig

    class Reached(Exception):
        pass

    def stage1_context(*a: object, **k: object) -> None:
        raise Reached

    monkeypatch.setattr(fit_mod, "_stage1_context", stage1_context)
    with pytest.raises(Reached):
        fit_mod.fit(_fi(), speed=SpeedConfig(), stop=None, log=lambda _: None, devices=("cpu",))  # type: ignore[arg-type]
