from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image


def load_generator() -> Any:
    path = (
        Path(__file__).resolve().parents[1]
        / "graphs"
        / "generate_model_scale_prefix_projections.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_model_scale_prefix_projections", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matrix_preserves_each_measured_prefix_and_scales_target_compute() -> None:
    module = load_generator()
    rows = module.build_projection_matrix()

    assert module.TITLE == "Inference at Scale: 88.6% savings"
    assert module.Y_AXIS_LABEL == "Time (TTFT) ms"
    assert module._time_formatter(50) == "50"
    assert module._time_formatter(5_000) == "5,000"
    assert module.TRUSTAI_LINESTYLE == ":"
    assert len(rows) == len(module.PREFIX_TOKENS) * len(module.TARGET_SIZES_B)
    for index, prefix in enumerate(module.PREFIX_TOKENS):
        selected = [row for row in rows if row["prefix_tokens"] == prefix]
        measured, projected_70b, projected_405b = selected
        assert measured["status"] == "measured"
        assert measured["native_h100_equivalent_ms"] == pytest.approx(
            module.NATIVE_ANCHOR_MS[index]
        )
        assert measured["trustai_h100_equivalent_ms"] == pytest.approx(
            module.TRUSTAI_ANCHOR_MS[index]
        )

        handoff = (
            module.TRUSTAI_ANCHOR_MS[index] - module.SOURCE_PREFILL_ANCHOR_MS[index]
        )
        for row in (projected_70b, projected_405b):
            scale = row["target_parameters_b"] / module.ANCHOR_TARGET_B
            assert row["native_h100_equivalent_ms"] == pytest.approx(
                module.NATIVE_ANCHOR_MS[index] * scale
            )
            assert row["trustai_h100_equivalent_ms"] == pytest.approx(
                module.SOURCE_PREFILL_ANCHOR_MS[index] + handoff * scale
            )
            assert row["status"] == "projection"


def test_anchor_constants_match_final_campaign_artifact() -> None:
    module = load_generator()
    source = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "minitron-llama-blog-20260819T000500Z"
        / "ttft"
        / "final"
        / "ttft-cost.json"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    cells = sorted(
        (
            cell
            for cell in payload["cells"]
            if cell["prefix_length"] in module.PREFIX_TOKENS
        ),
        key=lambda cell: cell["prefix_length"],
    )

    assert tuple(cell["prefix_length"] for cell in cells) == module.PREFIX_TOKENS
    assert (
        tuple(cell["methods"]["target_native"]["e2e"]["p50_ms"] for cell in cells)
        == module.NATIVE_ANCHOR_MS
    )
    assert (
        tuple(cell["component_timings"]["source_prefill"]["p50_ms"] for cell in cells)
        == module.SOURCE_PREFILL_ANCHOR_MS
    )
    assert (
        tuple(cell["methods"]["optimized_mapped"]["e2e"]["p50_ms"] for cell in cells)
        == module.TRUSTAI_ANCHOR_MS
    )


def test_render_writes_launch_png_and_traceable_sidecar(tmp_path: Path) -> None:
    module = load_generator()
    png, sidecar = module.render(tmp_path / "nested" / "model-scale.png")

    assert png.exists()
    assert sidecar.exists()
    with Image.open(png) as image:
        assert image.width >= 2_000
        assert image.height >= 1_200
        assert image.info["Title"] == "Inference at Scale: 88.6% savings"
        assert image.info["Status"] == "8B measured; 70B and 405B planning projections"

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "trustai.model-scale-prefix-projection.v1"
    assert payload["measured_anchor"]["prefix_tokens"] == [8_192, 16_384]
    assert len(payload["projections"]) == 6
    assert {row["target_parameters_b"] for row in payload["projections"]} == {
        8,
        70,
        405,
    }
    assert payload["assumptions"]["metric"].startswith("H100-equivalent active compute")
    assert payload["assumptions"]["compatibility"].startswith("hypothetical")


def test_rendered_graph_has_white_background_and_two_visible_prefix_colors(
    tmp_path: Path,
) -> None:
    module = load_generator()
    png, _ = module.render(tmp_path / "visual-acceptance.png")

    with Image.open(png) as image:
        pixels = np.asarray(image.convert("RGB"))
    red, green, blue = (pixels[..., index] for index in range(3))
    color_masks = {
        "8k_orange": (red > 170) & (green > 70) & (green < 160) & (blue < 70),
        "16k_green": (green > 100) & (red < 50) & (blue < 160),
        "savings_red": (red > 140) & (green < 110) & (blue < 100),
    }

    assert np.mean(np.all(pixels >= 245, axis=2)) > 0.85
    assert all(np.count_nonzero(mask) > 5_000 for mask in color_masks.values())


def test_cli_runs_outside_repo_and_is_deterministic(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "graphs"
        / "generate_model_scale_prefix_projections.py"
    )
    first = tmp_path / "first" / "model-scale.png"
    second = tmp_path / "second" / "model-scale.png"

    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--output" in help_result.stdout

    for output in (first, second):
        result = subprocess.run(
            [sys.executable, str(script), "--output", str(output)],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        assert result.stdout.splitlines() == [
            str(output),
            str(output.with_suffix(".json")),
        ]
        assert output.exists()
        assert output.with_suffix(".json").exists()

    assert first.read_bytes() == second.read_bytes()
    assert (
        first.with_suffix(".json").read_bytes()
        == second.with_suffix(".json").read_bytes()
    )


def test_cli_rejects_non_png_without_partial_artifacts(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "graphs"
        / "generate_model_scale_prefix_projections.py"
    )
    output = tmp_path / "invalid.svg"
    result = subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "output must use a .png extension" in result.stderr
    assert not output.exists()
    assert not output.with_suffix(".json").exists()


@pytest.mark.parametrize("suffix", ["", ".svg", ".jpg", ".json"])
def test_render_rejects_non_png_output(tmp_path: Path, suffix: str) -> None:
    module = load_generator()
    output = tmp_path / f"invalid{suffix}"
    with pytest.raises(ValueError, match=r"\.png extension"):
        module.render(output)
    assert not output.exists()
