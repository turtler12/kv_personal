from __future__ import annotations

from pathlib import Path

import pytest

from kvt.config.load import load_pipeline
from kvt.config.schema import ConfigError, SpeedConfig

PIPELINE = Path("configs/pipelines/qwen3.5-4b-q38-taskmaps-dev20-20261122.toml")


def test_moments_chunk_rows_validation() -> None:
    assert SpeedConfig().moments_chunk_rows == 4096
    assert SpeedConfig().slot_gather_chunk_rows == 4096
    assert SpeedConfig(moments_chunk_rows=1).moments_chunk_rows == 1
    assert SpeedConfig(slot_gather_chunk_rows=1).slot_gather_chunk_rows == 1
    with pytest.raises(ConfigError, match="moments_chunk_rows must be >= 1"):
        SpeedConfig(moments_chunk_rows=0)
    with pytest.raises(ConfigError, match="slot_gather_chunk_rows must be >= 1"):
        SpeedConfig(slot_gather_chunk_rows=0)
    assert SpeedConfig().fit_tensor_parallel is None
    assert SpeedConfig(fit_tensor_parallel="auto").fit_tensor_parallel == "auto"
    assert SpeedConfig(fit_tensor_parallel=2).fit_tensor_parallel == 2
    with pytest.raises(ConfigError, match="fit_tensor_parallel must be"):
        SpeedConfig(fit_tensor_parallel=0)


def test_qwen38_deveval_pipeline_bounds_exact_source_prefill() -> None:
    speed = load_pipeline(PIPELINE).speed
    assert speed.tensor_parallel == "off"
    assert speed.fit_tensor_parallel == 2
    assert speed.prefill_chunk == 1024
    assert speed.recompute is True
    assert speed.moments_chunk_rows == 256
    assert speed.slot_gather_chunk_rows == 256
