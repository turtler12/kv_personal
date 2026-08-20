from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    assert payload["assumptions"]["quality"].startswith("not projected")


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
        assert image.size == (2325, 1347)
        assert image.info["Title"] == "Projected prefill savings grow with larger Llama targets"
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "trustai.larger-model-prefill-projection.v1"
    assert payload["measured_anchor"]["prefix_tokens"] == 16_384
