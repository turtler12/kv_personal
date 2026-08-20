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
        / "generate_larger_model_projections.py"
    )
    spec = importlib.util.spec_from_file_location("generate_larger_model_projections", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_projection_preserves_anchor_and_applies_declared_scaling() -> None:
    module = load_generator()
    measured, projected_70b, projected_405b = module.build_projections()

    assert measured["status"] == "measured"
    assert measured["native_h100_equivalent_ms"] == pytest.approx(module.NATIVE_E2E_MS)
    assert measured["trustai_h100_equivalent_ms"] == pytest.approx(module.TRANSFER_E2E_MS)
    assert measured["compute_saved_percent"] == pytest.approx(17.7694438)

    for row in (projected_70b, projected_405b):
        scale = row["target_parameters_b"] / module.ANCHOR_TARGET_B
        assert row["status"] == "projection"
        assert row["native_h100_equivalent_ms"] == pytest.approx(module.NATIVE_E2E_MS * scale)
        assert row["trustai_h100_equivalent_ms"] == pytest.approx(
            module.SOURCE_PREFILL_MS + module.HANDOFF_MS * scale
        )

    for row in (measured, projected_70b, projected_405b):
        native_ms = row["native_h100_equivalent_ms"]
        trustai_ms = row["trustai_h100_equivalent_ms"]
        assert 0 < trustai_ms < native_ms
        assert row["compute_saved_ms"] == pytest.approx(native_ms - trustai_ms)
        assert row["compute_saved_percent"] == pytest.approx(
            100 * (native_ms - trustai_ms) / native_ms
        )
        assert row["native_cost_per_million_usd"] == pytest.approx(
            native_ms * module.H100_HOURLY_USD / 3_600 * 1_000
        )
        assert row["trustai_cost_per_million_usd"] == pytest.approx(
            trustai_ms * module.H100_HOURLY_USD / 3_600 * 1_000
        )
        assert row["cost_saved_per_million_usd"] == pytest.approx(
            row["native_cost_per_million_usd"]
            - row["trustai_cost_per_million_usd"]
        )

    assert [row["compute_saved_percent"] for row in module.build_projections()] == sorted(
        row["compute_saved_percent"] for row in module.build_projections()
    )


def test_render_writes_png_and_traceable_sidecar(tmp_path: Path) -> None:
    module = load_generator()
    png, sidecar = module.render(tmp_path / "projection.png")

    assert png.exists()
    assert sidecar.exists()
    with Image.open(png) as image:
        assert image.width >= 2_000
        assert image.height >= 1_200
        assert image.info["Status"] == "8B measured; 70B and 405B planning projections"

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["status"] == "planning_projection"
    assert [row["target_parameters_b"] for row in payload["projections"]] == [8, 70, 405]
    assert payload["assumptions"]["target_selection"].startswith("70B and 405B")
    assert payload["assumptions"]["compatibility"].startswith("hypothetical")
    assert payload["assumptions"]["quality"].startswith("not projected")


def test_rendered_graph_has_three_visible_launch_style_panels(tmp_path: Path) -> None:
    module = load_generator()
    png, _ = module.render(tmp_path / "visual-acceptance.png")

    with Image.open(png) as image:
        pixels = np.asarray(image.convert("RGB"))
    height, width, channels = pixels.shape
    assert (height, width, channels) == (1_350, 2_400, 3)
    assert np.mean(np.all(pixels < 8, axis=2)) > 0.80
    # The user explicitly removed the subtitle and both footer lines. Their
    # former canvas bands must remain fully blank while the new title renders.
    assert np.count_nonzero(np.any(pixels[120:190] > 16, axis=2)) == 0
    assert np.count_nonzero(np.any(pixels[1_210:1_350] > 16, axis=2)) == 0
    assert np.count_nonzero(np.any(pixels[40:115] > 16, axis=2)) > 10_000

    panels = [
        pixels[int(height * 0.15) : int(height * 0.88), int(width * left) : int(width * right)]
        for left, right in ((0, 0.333), (0.333, 0.667), (0.667, 1))
    ]
    color_masks = []
    for panel in panels:
        red, green, blue = (panel[..., index] for index in range(3))
        color_masks.append(
            {
                "cyan": (blue > 150) & (green > 100) & (red < 100) & (blue - red > 80),
                "orange": (red > 200) & (green > 60) & (green < 180) & (blue < 100),
                "green": (green > 150) & (red < 120) & (blue < 160) & (green - red > 80),
                "native_gray": (
                    (red > 30)
                    & (red < 140)
                    & (np.abs(red.astype(int) - green.astype(int)) < 8)
                    & (np.abs(red.astype(int) - blue.astype(int)) < 8)
                ),
            }
        )

    assert np.count_nonzero(color_masks[0]["cyan"]) > 50_000
    assert np.count_nonzero(color_masks[1]["orange"]) > 20_000
    assert np.count_nonzero(color_masks[2]["green"]) > 20_000
    assert all(np.count_nonzero(mask["native_gray"]) > 65_000 for mask in color_masks)
    assert np.count_nonzero(color_masks[0]["orange"]) == 0
    assert np.count_nonzero(color_masks[0]["green"]) == 0
    assert np.count_nonzero(color_masks[1]["cyan"]) == 0
    assert np.count_nonzero(color_masks[2]["cyan"]) == 0

    # Validate the final visible labels rather than relying on source strings:
    # TrustAI and Open source inference must occupy separate pixel regions.
    for index, (left, right) in enumerate(((0, 800), (800, 1_600), (1_600, 2_400))):
        label_band = pixels[1_125:1_210, left:right]
        red, green, blue = (label_band[..., channel] for channel in range(3))
        accent = (
            ((blue > 150) & (green > 100) & (red < 100))
            if index == 0
            else (
                ((red > 200) & (green > 60) & (green < 180) & (blue < 100))
                if index == 1
                else ((green > 150) & (red < 120) & (blue < 160))
            )
        )
        gray = (
            (red > 70)
            & (red < 160)
            & (np.abs(red.astype(int) - green.astype(int)) < 8)
            & (np.abs(red.astype(int) - blue.astype(int)) < 8)
        )
        accent_x = np.where(accent)[1]
        gray_x = np.where(gray)[1]
        assert accent_x.size > 2_000
        assert gray_x.size > 3_000
        assert gray_x.min() - accent_x.max() > 80


def test_cli_runs_outside_repo_and_reports_both_artifacts(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "graphs"
        / "generate_larger_model_projections.py"
    )
    output = tmp_path / "nested" / "larger-models.png"

    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--output" in help_result.stdout

    result = subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    sidecar = output.with_suffix(".json")
    assert result.stdout.splitlines() == [str(output), str(sidecar)]
    assert output.exists()
    assert sidecar.exists()
    with Image.open(output) as image:
        assert image.size == (2400, 1350)
        assert image.info["Title"] == "Time (TTFT) and cost saved at scale"
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "trustai.larger-model-prefill-projection.v1"
    assert payload["measured_anchor"]["prefix_tokens"] == 16_384


@pytest.mark.parametrize("suffix", ["", ".jpg", ".json", ".svg"])
def test_render_rejects_non_png_outputs_without_partial_artifacts(
    tmp_path: Path, suffix: str
) -> None:
    module = load_generator()
    output = tmp_path / f"invalid{suffix}"

    with pytest.raises(ValueError, match=r"\.png extension"):
        module.render(output)

    assert not output.exists()
    assert not output.with_suffix(".json").exists()


def test_cli_rejects_non_png_output_cleanly(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "graphs"
        / "generate_larger_model_projections.py"
    )
    output = tmp_path / "projection.svg"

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


def test_generator_forces_headless_backend() -> None:
    module = load_generator()
    assert module.matplotlib.get_backend().lower() == "agg"
