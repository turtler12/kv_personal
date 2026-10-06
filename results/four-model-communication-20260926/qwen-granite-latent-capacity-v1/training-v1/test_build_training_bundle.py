from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from copy import deepcopy

import pytest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "latent_training_builder_tested", ROOT / "build_training_bundle.py"
)
assert spec and spec.loader
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_actual_accepted_predecessor_metadata_and_helpers_are_present():
    base_path = builder.BASE / "protocol-gh200-v1.json"
    phase_path = builder.FEASIBILITY / "protocol-gh200-v1.json"
    base_raw, base_binding = builder.read_bound(base_path)
    phase_raw, phase_binding = builder.read_bound(phase_path)
    assert base_binding["sha256"] == builder.BASE_SHA
    assert phase_binding["sha256"] == builder.FEASIBILITY_SHA
    base, phase = json.loads(base_raw), json.loads(phase_raw)
    for key in builder.BASE_METADATA:
        raw, record = builder.read_bound(
            builder.BASE / "upload-v1" / Path(base[key]["path"]).name
        )
        assert builder.same(record, base[key]) and len(raw) == record["bytes"]
    for key in builder.FRESH_FIELDS.values():
        _, record = builder.read_bound(
            builder.FEASIBILITY / "upload-v1" / Path(phase[key]["path"]).name
        )
        assert builder.same(record, phase[key])
    for row in phase["helpers"].values():
        _, record = builder.read_bound(
            builder.FEASIBILITY / "upload-v1" / Path(row["path"]).name
        )
        assert builder.same(record, row)
    accepted = json.loads(
        (builder.FEASIBILITY / "feasibility-independent-acceptance-v1.json").read_text()
    )
    assert (
        builder.read_bound(Path(accepted["result"]["path"]))[1]["sha256"]
        == accepted["result"]["sha256"]
    )
    assert (
        builder.read_bound(Path(accepted["physical_closure"]["path"]))[1]["sha256"]
        == accepted["physical_closure"]["sha256"]
    )


def test_actual_inputs_validate_with_producer_without_tensor_reads(
    tmp_path, monkeypatch
):
    root = tmp_path / "training-v1"
    root.mkdir()
    for name in builder.REVIEWED:
        shutil.copyfile(builder.ROOT / name, root / name)
    review = {
        "schema": "qwen-granite-latent-capacity-paired-training-code-review/v1",
        "verdict": "APPROVE_FIXED_PAIRED_LATENT_CAPACITY_TRAINING_CODE",
        "approved": True,
        "files": {
            name: builder.read_bound(root / name)[1] for name in builder.REVIEWED
        },
        **builder.FLAGS,
    }
    (root / "training-code-review-v1.json").write_bytes(builder.encoded(review))
    monkeypatch.setattr(builder, "ROOT", root)

    config, files = builder.inputs()
    accepted = json.loads(
        (builder.FEASIBILITY / "feasibility-independent-acceptance-v1.json").read_text()
    )
    assert builder.same(config["feasibility_result"], accepted["result"])
    assert builder.same(
        config["feasibility_physical_closure"], accepted["physical_closure"]
    )

    code = tmp_path / "remote-code-v1"
    code.mkdir()
    for name, raw in files.items():
        (code / name).write_bytes(raw)

    def remap(value):
        if isinstance(value, dict):
            if {"path", "bytes", "sha256"} <= set(value):
                name = Path(str(value["path"])).name
                if name in files:
                    value["path"] = str(code / name)
            for nested in value.values():
                remap(nested)
        elif isinstance(value, list):
            for nested in value:
                remap(nested)

    remap(config)
    config["manifest"]["path"] = str(
        builder.CAMPAIGN
        / "qwen-granite-adapter-fit-map-retry-v1/upload-v1/roster-manifest-v1.json"
    )
    config_path = tmp_path / "protocol-gh200-v1.json"
    config_path.write_bytes(builder.encoded(config))
    phase_spec = importlib.util.spec_from_file_location(
        "latent_training_actual_config_tested", code / "training_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    phase_spec.loader.exec_module(phase)
    original_check = phase.check
    serialization_records = tuple(config["serialization_sources"].values())

    def check_with_remote_runtime(record):
        if any(record is candidate for candidate in serialization_records):
            return Path(str(record["path"]))
        return original_check(record)

    def stat_only(record):
        assert set(record) >= {"path", "bytes", "sha256"}
        assert str(record["path"]).endswith(".pt")
        return Path(str(record["path"]))

    monkeypatch.setattr(phase, "check", check_with_remote_runtime)
    monkeypatch.setattr(phase, "stat_check", stat_only)
    validated = phase.validate_config(
        config, config_path, hashlib.sha256(config_path.read_bytes()).hexdigest()
    )
    assert len(validated["schedule"]) == 960
    assert (
        validated["validation_ids"]
        == json.loads((code / "data.json").read_text())["validation_ids"]
    )

    sentinel = tmp_path / "unauthorized-helper-executed"
    hostile_raw = (
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('executed')\n"
    ).encode()
    hostile_path = code / "helper-capacity_adapter-hostile.py"
    hostile_path.write_bytes(hostile_raw)
    hostile = deepcopy(config)
    hostile["helpers"]["capacity_adapter"] = builder.binding(hostile_raw, hostile_path)
    hostile_path_config = tmp_path / "hostile-protocol.json"
    hostile_path_config.write_bytes(builder.encoded(hostile))
    with pytest.raises(phase.TrainingPhaseError, match="helper authorization"):
        phase.validate_config(
            hostile,
            hostile_path_config,
            hashlib.sha256(hostile_path_config.read_bytes()).hexdigest(),
        )
    assert not sentinel.exists()


def test_immutable_outputs_block_before_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    (tmp_path / "upload-v1").mkdir()
    monkeypatch.setattr(builder, "inputs", lambda: pytest.fail("must not read inputs"))
    with pytest.raises(FileExistsError):
        builder.build()


def test_read_bound_refuses_tensor_and_symlink(tmp_path):
    with pytest.raises(ValueError, match="metadata/code"):
        builder.read_bound(tmp_path / "historical.pt")
    source = tmp_path / "source.json"
    source.write_bytes(b"{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(source)
    with pytest.raises(OSError):
        builder.read_bound(link)
    raw, record = builder.read_bound(source)
    assert record["sha256"] == hashlib.sha256(raw).hexdigest()
