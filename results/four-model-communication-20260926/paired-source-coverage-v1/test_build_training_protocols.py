from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("coverage_protocol_builder_test", HERE / "build_training_protocols.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, value: Any = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if value is None:
        value = {}
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_builder_predeclares_matched_116_update_arms(tmp_path: Path) -> None:
    builder = _load()
    builder.HERE = tmp_path / "paired-source-coverage-v1"
    builder.REMOTE = Path("/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1")
    pilot_path = tmp_path / "cuda-training-pilot-v1/protocol-candidate-v7.json"
    _write(pilot_path, {
        "code_files": {"pilot_runtime.py": {"path": "/remote/pilot.py", "sha256": "a" * 64, "bytes": 1}},
        "arguments": {"checkpoint": "/remote/parent.pt"},
    })
    base_record = {"path": "/remote/base", "sha256": "b" * 64, "bytes": 1}
    capture = {
        "code": {name: dict(base_record) for name in ("capture_driver", "pair_prepare", "pair_capture")},
        "inputs": {"prepared": dict(base_record), "study_plan": dict(base_record)},
        "base": {"plan": dict(base_record)},
    }
    _write(builder.HERE / "capture-protocol-v1.json", capture)
    for name in (
        "study_driver.py", "pair_train.py", "pair_training_stage.py", "launch_study.py",
        "development-decision-contract-v2.json",
    ):
        _write(builder.HERE / name)
    for location in (
        "capture-v1/DONE.json", "capture-v1/result.json", "capture-v1.exit.json",
        "capture-release-v1.json", "capture-v1/source/capture-manifest.json",
        "capture-artifact-verification-v1.json",
    ):
        _write(builder.HERE / "retrieved-capture-v1" / location)

    builder.build()

    for arm in ("broad", "repetition"):
        value = json.loads((builder.HERE / f"training-protocol-{arm}-v1.json").read_text())
        assert value["schema"] == "paired-source-coverage-training-protocol/v1"
        assert value["arm"] == arm
        assert value["updates"] == 116 and value["case_count"] == 29
        assert value["timeout_seconds"] == 1800
        assert value["inputs"]["decision_contract"]["path"].endswith(
            "development-decision-contract-v2.json"
        )
        assert value["quality_certified"] is False
        assert value["promotion_allowed"] is False
