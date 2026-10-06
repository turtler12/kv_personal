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
    "cache_training_builder_tested", ROOT / "build_training_bundle.py"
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
    for name in (
        "runtime-serialization-amendment-v1.json",
        "runtime-serialization-independent-review-v1.json",
    ):
        shutil.copyfile(builder.ROOT / name, root / name)
    review = {
        "schema": "qwen-granite-cache-supervision-paired-training-code-review/v1",
        "verdict": "APPROVE_FIXED_PAIRED_CACHE_SUPERVISION_TRAINING_CODE",
        "approved": True,
        "files": {
            name: builder.read_bound(root / name)[1] for name in builder.REVIEWED
        },
        **builder.FLAGS,
    }
    (root / "training-code-review-v1.json").write_bytes(builder.encoded(review))
    monkeypatch.setattr(builder, "ROOT", root)
    capture = tmp_path / "capture-v1"
    result_path = capture / "retrieved-capture-v1/run-v1/result.json"
    physical_path = capture / "capture-physical-closure-v1.json"
    acceptance_path = capture / "capture-independent-acceptance-v1.json"
    result_path.parent.mkdir(parents=True)
    result = {
        "schema": "qwen-granite-cache-supervision-source-capture-result/v1",
        "config_sha256": "c" * 64,
        "training_cases": 0,
        "dev_cases": 64,
    }
    result_path.write_bytes(builder.encoded(result))
    physical = {
        "schema": "qwen-granite-cache-supervision-source-capture-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "config": {"sha256": "c" * 64},
        "result": builder.read_bound(result_path)[1],
        "new_tensor_files_rehashed": 64,
        "historical_files_rehashed": 0,
        **builder.FLAGS,
    }
    physical_path.write_bytes(builder.encoded(physical))
    acceptance = {
        "schema": "qwen-granite-cache-supervision-source-capture-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_SOURCE_CAPTURE",
        "approved": True,
        "config_sha256": "c" * 64,
        "result": builder.read_bound(result_path)[1],
        "physical_closure": builder.read_bound(physical_path)[1],
        **builder.FLAGS,
    }
    acceptance_path.write_bytes(builder.encoded(acceptance))
    monkeypatch.setattr(builder, "CAPTURE", capture)

    config, files = builder.inputs()
    assert len(files) == 48
    accepted = json.loads(
        (builder.FEASIBILITY / "feasibility-independent-acceptance-v1.json").read_text()
    )
    assert builder.same(config["feasibility_result"], accepted["result"])
    assert builder.same(
        config["feasibility_physical_closure"], accepted["physical_closure"]
    )
    frozen_config, frozen_files = deepcopy(config), dict(files)
    monkeypatch.setattr(
        builder, "inputs", lambda: (deepcopy(frozen_config), dict(frozen_files))
    )
    built = builder.build()
    assert built["files"] == 49
    operator_spec = importlib.util.spec_from_file_location(
        "cache_training_transport_tested", root / "operate_training.py"
    )
    assert operator_spec and operator_spec.loader
    operator = importlib.util.module_from_spec(operator_spec)
    operator_spec.loader.exec_module(operator)
    setattr(operator, "ROOT", root)
    verified_bytes = operator._verified_bytes
    transport_path = (
        builder.CAMPAIGN / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    )
    setattr(
        operator,
        "_verified_bytes",
        lambda path: verified_bytes(transport_path if not path.exists() else path),
    )
    manifest, _manifest_sha, _archive_sha, protocol_sha = (
        operator.transport()._local_bundle("gh200")
    )
    assert len(manifest["files"]) == operator.EXACT_PAYLOAD_FILES == 49
    assert protocol_sha == built["config"]["sha256"]
    manifest_path = root / "upload-manifest-v1.json"
    short = json.loads(manifest_path.read_text())
    short["files"].pop(next(iter(short["files"])))
    manifest_path.write_bytes(builder.encoded(short))
    with pytest.raises(ValueError, match="invalid local upload manifest"):
        operator.transport()._local_bundle("gh200")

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
        "cache_training_actual_config_tested", code / "training_phase.py"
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
    hostile_path = code / "helper-objective_switch-hostile.py"
    hostile_path.write_bytes(hostile_raw)
    hostile = deepcopy(config)
    hostile["helpers"]["objective_switch"] = builder.binding(hostile_raw, hostile_path)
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
