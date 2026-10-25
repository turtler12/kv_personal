"""``kvt smoke`` on tiny CPU checkpoints: the slot round trip of a GQA and an MLA model passes S1; a pair smoke over an
identity map reproduces the receiver's own decode."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt import smoke
from tests.evals.h_evals_util import identity_map
from tests.fixtures.tiny_models import build


@pytest.mark.parametrize("name", ["qwen3", "glm_moe_dsa"])
def test_smoke_model_round_trip(tmp_path: Path, name: str) -> None:
    got = smoke.smoke_model(build(name, tmp_path).spec, length=48, greedy=8, devices=("cpu",))
    assert got["pass"] and got["kl"] < smoke.KL_PASS, got


def test_smoke_pair_identity_map(tmp_path: Path) -> None:
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.base import Placement

    spec = build("qwen3", tmp_path).spec
    smap = identity_map(registry.load(spec, Placement(("cpu",)), speed=SpeedConfig()))
    got = smoke.smoke_pair(spec, spec, smap, map_dtype=torch.float32, length=40, greedy=8, devices=("cpu",))
    assert got["pass"] and got["kl"] < smoke.KL_PASS and got["greedy_agree"] == 1.0, got
