"""``kvt list`` / ``kvt show`` / ``kvt run --plan`` through the CLI parser (CPU, configs only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvt.cli import LIST_KINDS, main
from kvt.config.keys import STEP_EXTENTS
from kvt.pipeline.steps import STEP_KINDS
from tests.pins_pending import PINS_PENDING

REPO = Path(__file__).resolve().parents[2]


def test_step_kinds_match_the_step_extents() -> None:
    assert set(STEP_KINDS) == set(STEP_EXTENTS)


@pytest.mark.parametrize("kind", LIST_KINDS)
def test_list_every_kind(kind: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", kind]) == 0
    assert capsys.readouterr().out.strip()


def test_show_resolves_configs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["show", "models", "qwen3-8b"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "qwen3-8b"
    assert main(["show", "methods", "kvlingo-task", "--task", "quality"]) == 0
    assert json.loads(capsys.readouterr().out)["stage2"]["data"]["task"].startswith("quality")


@PINS_PENDING
def test_run_plan(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(REPO / "configs" / "pipelines" / "smoke.toml"), "--plan", "--gpus", "8x141"]) == 0
    assert capsys.readouterr().out.startswith("pipeline smoke: ")
