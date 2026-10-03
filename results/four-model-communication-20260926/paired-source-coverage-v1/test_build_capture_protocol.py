from __future__ import annotations

import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "coverage_build_capture_protocol", HERE / "build_capture_protocol.py"
)
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def test_actual_protocol_build_binds_new_code_and_reuses_reviewed_inputs(tmp_path: Path) -> None:
    destination = tmp_path / "protocol.json"
    protocol = builder.build(
        HERE / "prepared-pairs-v1.json",
        HERE / "selection-v1.json",
        HERE / "schedules-v1.json",
        destination,
    )
    assert protocol["schema"] == "paired-source-coverage-capture-protocol/v1"
    assert (protocol["case_count"], protocol["capture_count"]) == (29, 58)
    assert protocol["timeout_seconds"] == 1800
    assert protocol["raw_content_bytes"] == 8_977_121_280
    assert protocol["capture_storage_budget"] == builder.CAPTURE_STORAGE_BUDGET
    assert protocol["capture_storage_budget"]["phase_peak_bytes"] == 42_959_372_288
    assert set(protocol["code"]) == {"capture_driver", "pair_prepare", "pair_capture", "launch"}
    assert protocol["prepared_bindings"]["geometry_audit"]["path"].startswith(
        "/home/ubuntu/model-mesh-20260926/paired-source-objective-v1/"
    )
    assert protocol["prepared_bindings"]["decision_contract"] == protocol["inputs"]["decision_contract"]
    manifest = json.loads((tmp_path / "capture-upload-manifest-v1.json").read_text())
    assert manifest["private_derived_tensors"] is False
    assert len(manifest["files"]) == 10  # four code, three data, plan, contract, protocol
    assert "geometry_audit" in manifest["reused_remote_bindings"]


def test_builder_rejects_schedule_artifact_drift(tmp_path: Path) -> None:
    schedules = json.loads((HERE / "schedules-v1.json").read_text())
    schedules["repetition"][0] = schedules["repetition"][1]
    changed = tmp_path / "schedules.json"
    changed.write_text(json.dumps(schedules))
    try:
        builder.build(
            HERE / "prepared-pairs-v1.json",
            HERE / "selection-v1.json",
            changed,
            tmp_path / "protocol.json",
        )
    except ValueError as error:
        assert "schedule artifact differs" in str(error)
    else:
        raise AssertionError("drifted schedules were accepted")
