"""Public CLI integration tests for the staged KV-transfer workflow."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from router.research.real_kv_transfer import cli
from router.research.real_kv_transfer.pipeline import StageResult

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG = _REPO_ROOT / "configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml"
_MODULE = "router.research.real_kv_transfer"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", _MODULE, *args],
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_public_stage0_command_emits_json_and_immutable_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"

    completed = _run_cli(
        "--config",
        str(_CONFIG),
        "--run-dir",
        str(run_dir),
        "--json",
        "stage0",
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["stage"] == "stage0"
    assert payload["passed"] is True
    assert payload["metrics"]["same_model_control_passed"] is True
    assert payload["metrics"]["mapping_improved_cache"] is True
    assert payload["metrics"]["mapping_improved_logits"] is True
    assert json.loads((run_dir / "stages/stage0.json").read_text()) == payload
    assert (run_dir / "stages/stage0.json.sha256").is_file()
    assert (run_dir / "run_manifest.json.sha256").is_file()


def test_public_smoke_refuses_missing_prerequisites_before_download(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"

    completed = _run_cli(
        "--config",
        str(_CONFIG),
        "--run-dir",
        str(run_dir),
        "--json",
        "smoke",
    )

    assert completed.returncode == 2
    assert "required prior stage 'doctor' has not run" in completed.stderr
    assert not (run_dir / "compatibility_manifest.json").exists()
    assert not (run_dir / "stages/smoke.json").exists()


def test_public_cli_rejects_reusing_run_directory_with_changed_config(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    first = _run_cli(
        "--config",
        str(_CONFIG),
        "--run-dir",
        str(run_dir),
        "--json",
        "stage0",
    )
    assert first.returncode == 0, first.stderr
    manifest_before = (run_dir / "run_manifest.json").read_bytes()
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        _CONFIG.read_text(encoding="utf-8").replace("seed: 20260809", "seed: 20260810"),
        encoding="utf-8",
    )

    completed = _run_cli(
        "--config",
        str(changed),
        "--run-dir",
        str(run_dir),
        "--json",
        "stage0",
    )

    assert completed.returncode == 2
    assert "run directory already belongs to a different config" in completed.stderr
    assert (run_dir / "run_manifest.json").read_bytes() == manifest_before


def test_public_report_refuses_missing_evaluation_artifact(tmp_path: Path) -> None:
    completed = _run_cli(
        "--config",
        str(_CONFIG),
        "--run-dir",
        str(tmp_path / "run"),
        "--json",
        "report",
    )

    assert completed.returncode == 2
    assert "evaluation.json" in completed.stderr
    assert completed.stdout == ""


def test_pilot_writes_final_report_after_quality_failure_and_skips_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class FakePipeline:
        def _stage(self, name: str, passed: bool = True) -> StageResult:
            calls.append(name)
            return StageResult(name, passed, {})

        def doctor(self) -> StageResult:
            return self._stage("doctor")

        def stage0(self) -> StageResult:
            return self._stage("stage0")

        def smoke(self) -> StageResult:
            return self._stage("smoke")

        def controls(self) -> StageResult:
            return self._stage("controls")

        def capture(self) -> StageResult:
            return self._stage("capture")

        def fit(self) -> StageResult:
            return self._stage("fit")

    pipeline = FakePipeline()

    def fake_stage(_pipeline: FakePipeline, name: str) -> StageResult:
        if name == "evaluate":
            calls.append(name)
            return StageResult(name, False, {}, ("quality failure",))
        if name == "latency":
            pytest.fail("latency must not run after a quality failure")
        method: Callable[[], StageResult] = getattr(_pipeline, name)
        return method()

    def fake_report(_pipeline: FakePipeline) -> StageResult:
        calls.append("report")
        return StageResult("report", False, {"outcome": "quality_failure"})

    monkeypatch.setattr(cli, "_run_stage", fake_stage)
    monkeypatch.setattr(cli, "run_report", fake_report)

    result = cli._run_pilot(pipeline)  # type: ignore[arg-type]

    assert result.stage == "report"
    assert result.passed is False
    assert calls == [
        "doctor",
        "stage0",
        "smoke",
        "controls",
        "capture",
        "fit",
        "evaluate",
        "report",
    ]
