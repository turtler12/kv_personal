from __future__ import annotations

import json
from pathlib import Path

import pytest

from router.research.real_kv_transfer import cross_family_scale72 as scale72


def test_checkpoint_steps_preserve_legacy_and_add_two_pass_schedule() -> None:
    assert scale72.checkpoint_steps(512) == (0, 128, 256, 384, 512)
    assert scale72.checkpoint_steps(1024) == (
        0, 128, 256, 384, 512, 640, 768, 896, 1024
    )


@pytest.mark.parametrize("steps", [0, 128, 513, 2048])
def test_checkpoint_steps_reject_unsupported_budgets(steps: int) -> None:
    with pytest.raises(ValueError, match="training steps"):
        scale72.checkpoint_steps(steps)


def test_checkpoint_paths_follow_frozen_config_budget(tmp_path: Path) -> None:
    (tmp_path / "train/checkpoints").mkdir(parents=True)
    (tmp_path / "config.json").write_text(json.dumps({"steps": 1024}) + "\n")
    expected = []
    for step in scale72.checkpoint_steps(1024):
        path = tmp_path / "train/checkpoints" / f"step-{step:05d}.pt"
        path.touch()
        expected.append(path)

    assert scale72._checkpoint_paths(tmp_path) == expected
