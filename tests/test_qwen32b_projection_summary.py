from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image


def load_generator() -> Any:
    path = (
        Path(__file__).resolve().parents[1]
        / "graphs"
        / "generate_qwen32b_projection_summary.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_qwen32b_projection_summary", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_projection_uses_qwen_32b_planning_values_and_requested_quality() -> None:
    module = load_generator()

    assert module.TARGET_TTFT_MS == pytest.approx(2864.4)
    assert module.TRUSTAI_TTFT_SHARE == pytest.approx(0.822)
    assert module.TRUSTAI_TTFT_MS == pytest.approx(2354.5368)
    assert module.TIME_SAVED_PCT == pytest.approx(17.8)
    assert module.TARGET_COST_PER_MILLION == pytest.approx(2785.0)
    assert module.COST_SAVED_SHARE == pytest.approx(0.23)
    assert module.TRUSTAI_COST_PER_MILLION == pytest.approx(2144.45)
    assert module.COST_SAVED_PER_MILLION == pytest.approx(640.55)
    assert module.TRUSTAI_QUALITY_PCT == 82.5
    assert module.TARGET_QUALITY_PCT == 100.0
    assert module.QUALITY_METRIC_LABEL == "(top-1 agreement)"


def test_main_renders_launch_graph_with_traceable_projection_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load_generator()
    output = tmp_path / "qwen32b.png"
    monkeypatch.setattr(module, "OUTPUT", output)

    module.main()

    assert output.exists()
    with Image.open(output) as image:
        assert image.size == (2372, 1327)
        assert image.info["Title"] == "Inference on Qwen 32B Model"
        assert image.info["Experiment"] == (
            "Projected Qwen 8B to Qwen 32B KV transfer scenario"
        )
        assert "TrustAI 2354.5 ms" in image.info["Time"]
        assert "open source inference 2864.4 ms" in image.info["Time"]
        assert "TrustAI $2144/M" in image.info["Cost"]
        assert "open source inference $2785/M" in image.info["Cost"]
        assert "$641/M saved" in image.info["Cost"]
        assert image.info["Quality"] == (
            "User-selected projection scenario: TrustAI 82.5%; open source inference "
            "100%; metric: top-1 agreement"
        )
        assert "not measured results" in image.info["Scope"]
        pixels = np.asarray(image.convert("RGB"))

    assert np.mean(np.all(pixels < 8, axis=2)) > 0.75
    third = pixels.shape[1] // 3
    panels = (pixels[:, :third], pixels[:, third : 2 * third], pixels[:, 2 * third :])
    cyan = (panels[0][..., 2] > 150) & (panels[0][..., 0] < 100)
    orange = (panels[1][..., 0] > 200) & (panels[1][..., 1] < 180)
    green = (panels[2][..., 1] > 150) & (panels[2][..., 0] < 120)
    assert np.count_nonzero(cyan) > 40_000
    assert np.count_nonzero(orange) > 40_000
    assert np.count_nonzero(green) > 40_000
