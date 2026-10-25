"""A built scorer environment is stored on durable once and a fresh pod restores it (same lock) instead of building."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

from kvt.scoring import harness


def _fake_script(env: Path) -> str:
    v = env / "venv"
    return f"""set -e
mkdir -p {v}/bin {v}/lib/python3.12/site-packages/fake-1.0.dist-info {env}/work
printf 'home = /usr/bin\\nversion = 3.12.0\\n' > {v}/pyvenv.cfg
ln -sf {sys.executable} {v}/bin/python
echo scratch > {env}/work/big
"""


def test_built_env_is_archived_and_restored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    (tmp_path / "durable").mkdir()
    h = harness.HARNESSES["math500"]
    monkeypatch.setitem(harness.HARNESSES, "math500", dataclasses.replace(h, script=_fake_script))
    env = harness.default_env("math500")
    built = harness.ensure("math500")
    archives = list(harness.archive_dir().glob(f"scorer-{env.name}-{built}.tar.zst"))
    assert len(archives) == 1 and archives[0].with_name(archives[0].name + ".sha256").exists()

    import shutil

    shutil.rmtree(env)
    monkeypatch.setitem(harness.HARNESSES, "math500", dataclasses.replace(h, script=lambda env: "exit 1"))
    assert harness.ensure("math500") == built                     # restored, not built (the build would fail)
    assert (env / "LOCK").read_text().strip() == built and not (env / "work").exists()
