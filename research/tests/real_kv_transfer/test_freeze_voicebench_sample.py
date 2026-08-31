from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "freeze_voicebench_sample.py"
)
spec = importlib.util.spec_from_file_location("freeze_voicebench_sample", MODULE_PATH)
assert spec is not None and spec.loader is not None
freeze = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = freeze
spec.loader.exec_module(freeze)


def test_selection_is_deterministic_unique_and_order_independent() -> None:
    identities = [f"mmsu/a.parquet:{index}" for index in range(100)]
    forward = freeze.choose_rows("mmsu", identities, count=16)
    reverse = freeze.choose_rows("mmsu", reversed(identities), count=16)

    assert forward == reverse
    assert len({row["identity"] for row in forward}) == 16
    assert forward == sorted(
        forward, key=lambda row: (row["selection_sha256"], row["identity"])
    )


def test_subset_name_is_part_of_the_selection_hash() -> None:
    identity = "shard.parquet:7"
    assert freeze.row_score("mmsu", identity) != freeze.row_score("bbh", identity)


def test_selection_fails_closed_when_subset_is_too_small() -> None:
    with pytest.raises(ValueError, match="only 2 rows"):
        freeze.choose_rows("ifeval", ["a:0", "a:1"], count=3)


def test_materializer_constants_match_frozen_evaluation_plan() -> None:
    assert freeze.DATASET_REVISION == "b02edcef1330480be3a11bd6f7434ac32f05ad08"
    assert freeze.SELECTION_PREFIX == "ultravox-audio-20260831-v1"
    assert freeze.SUBSETS == ("mmsu", "bbh", "ifeval")
    assert freeze.ROWS_PER_SUBSET == 64
