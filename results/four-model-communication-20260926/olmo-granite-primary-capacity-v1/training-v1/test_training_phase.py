from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Any
import zipfile

import pytest
import torch


HERE = Path(__file__).resolve().parent
PHASE_PATH = HERE / "training_phase.py"
STUDY = HERE.parent
RESULTS = STUDY.parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


phase = load(PHASE_PATH, "primary_capacity_training_phase_test_subject")


def bind(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_fixed_scientific_and_resource_contract() -> None:
    assert (
        phase.CONFIG_SCHEMA == "olmo-granite-primary-capacity-paired-training-config/v1"
    )
    assert (
        phase.RESULT_SCHEMA == "olmo-granite-primary-capacity-paired-training-result/v1"
    )
    assert (
        phase.CPU_SCHEMA
        == "olmo-granite-primary-capacity-paired-training-cpu-validation/v1"
    )
    assert phase.ARMS == ("fixed_primary_control", "independent_rank64_treatment")
    assert (phase.UPDATES, phase.PRIOR_UPDATES, phase.CUMULATIVE_UPDATES) == (
        2048,
        0,
        2048,
    )
    assert (
        phase.SCHEDULE_SHA256
        == "ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65"
    )
    assert (phase.TIMEOUT, phase.INNER_TIMEOUT, phase.SEED) == (9000, 8760, 2026100222)
    assert (phase.BASE_PARAMETERS, phase.TREATMENT_PARAMETERS) == (
        194_908_160,
        242_094_080,
    )
    assert len(phase.HELPERS) == 14
    assert set(phase.SERIALIZATION_SOURCE_SHA256) == {
        "serialization",
        "tensor",
        "serialization_config",
        "inline_container",
    }
    assert "serialization_sources" in phase.TOP_KEYS


def test_schedule_replays_actual_accepted_train2048_metadata() -> None:
    data = json.loads(
        (RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json").read_text()
    )
    rows = phase.schedule(data["training_order"])
    assert len(rows) == 2048
    assert phase.canonical(rows) == phase.SCHEDULE_SHA256
    changed = list(data["training_order"])
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(phase.TrainingPhaseError, match="schedule"):
        phase.schedule(changed)


def test_actual_full_train_source_inventory_and_physical_closure() -> None:
    data = json.loads(
        (RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json").read_text()
    )
    manifest = json.loads(
        (
            RESULTS
            / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
        ).read_text()
    )
    physical = json.loads(
        (
            RESULTS
            / "olmo-granite-route-v1/training-admission-retry-v1/upload-v1/capture-physical-closure-v1.json"
        ).read_text()
    )
    validator = load(
        STUDY / "feasibility-source-contract-v2/upload-v1/helper-predecessor_phase.py",
        "primary_capacity_source_physical_validator_test",
    )
    indexed = {str(row["id"]): row for row in data["training_cases"]}
    records = phase.validate_train_source_records(
        indexed, manifest, physical, validator
    )
    assert len(records) == 2048
    assert {row["case_id"] for row in records} == set(indexed)
    assert all(row["study_split"] == "training" for row in records)


def test_bound_snapshot_rejects_symlink_and_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "input.json"
    path.write_bytes(b'{"a":1}\n')
    record = bind(path)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    linked = {**record, "path": str(link)}
    with pytest.raises(phase.TrainingPhaseError, match="bound input changed"):
        phase.read_bound(linked)

    real_read = os.read
    replaced = False

    def replacing_read(descriptor: int, count: int) -> bytes:
        nonlocal replaced
        raw = real_read(descriptor, count)
        if raw and not replaced:
            replacement = tmp_path / "replacement.json"
            replacement.write_bytes(b'{"b":2}\n')
            os.replace(replacement, path)
            replaced = True
        return raw

    monkeypatch.setattr(phase.os, "read", replacing_read)
    with pytest.raises(phase.TrainingPhaseError, match="bound input changed"):
        phase.read_bound(record)


def test_helpers_compile_only_cached_reviewed_bytes(tmp_path: Path) -> None:
    helper = tmp_path / "helper.py"
    helper.write_text("VALUE = 1\n")
    record = bind(helper)
    snapshots = {str(helper): phase.read_bound(record)}
    helper.write_text("VALUE = 2\n")
    config = {"helpers": {name: record for name in phase.HELPER_IMPORT_ORDER}}
    modules = phase.load_helpers(config, snapshots)
    assert set(modules) == phase.HELPERS
    assert all(module.VALUE == 1 for module in modules.values())


def test_historical_load_uses_one_fd_and_rejects_replacement(tmp_path: Path) -> None:
    path = tmp_path / "source.pt"
    path.write_bytes(b"synthetic")
    observed = path.stat()
    record = {
        "file": {"path": str(path)},
        "stat_identity": {
            "path": str(path),
            "bytes": observed.st_size,
            "device": observed.st_dev,
            "inode": observed.st_ino,
            "mtime_ns": observed.st_mtime_ns,
        },
    }

    def load_ok(stream: Any, **kwargs: Any) -> dict[str, Any]:
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        assert stream.read() == b"synthetic"
        return {"ok": True}

    assert phase.load_historical(record, SimpleNamespace(load=load_ok)) == {"ok": True}

    def load_replace(stream: Any, **kwargs: Any) -> dict[str, Any]:
        value = load_ok(stream, **kwargs)
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"synthetic")
        os.replace(replacement, path)
        return value

    with pytest.raises(phase.TrainingPhaseError, match="stat identity changed"):
        phase.load_historical(record, SimpleNamespace(load=load_replace))


def test_actual_primary_capacity_adapter_state_and_serializer_order() -> None:
    capacity = load(
        STUDY / "adapter-v1/primary_capacity_adapter.py",
        "primary_capacity_training_adapter_test",
    )
    treatment = capacity.PrimaryCapacityPositionAwareAdapter(
        32, 8, 40, 4, rank=4, residual_rank=2
    )
    dimensions = {
        "source_layers": 32,
        "source_width": 8,
        "target_layers": 40,
        "target_width": 4,
        "rank": 4,
        "residual_rank": 2,
    }
    assert tuple(treatment.state_dict()) == phase.TREATMENT_STATE_NAMES
    copied = phase._plain_cpu_state(treatment, torch, phase.TREATMENT, dimensions)
    assert tuple(copied) == phase.TREATMENT_SERIALIZATION_NAMES
    assert len(copied) == 16
    assert len({value.untyped_storage().data_ptr() for value in copied.values()}) == 16
    base = capacity.PositionAwareAdapter(32, 8, 40, 4, rank=4, residual_rank=2)
    assert tuple(base.state_dict()) == phase.BASE_STATE_NAMES
    assert (
        tuple(phase._plain_cpu_state(base, torch, phase.CONTROL, dimensions))
        == phase.BASE_STATE_NAMES
    )
    roster = load(
        STUDY / "feasibility-source-contract-v2/upload-v1/helper-roster_runtime.py",
        "primary_capacity_training_roster_test",
    )
    control_manifest = roster.parameter_manifest(torch, base)
    treatment_manifest = roster.parameter_manifest(torch, treatment)
    assert [row["name"] for row in control_manifest["tensors"]] == sorted(
        set(phase.BASE_STATE_NAMES) - {"selected"}
    )
    assert [row["name"] for row in treatment_manifest["tensors"]] == sorted(
        set(phase.TREATMENT_STATE_NAMES) - {"selected"}
    )
    assert (control_manifest["tensor_count"], treatment_manifest["tensor_count"]) == (
        13,
        15,
    )


def test_validated_config_keys_feed_fresh_adapter_without_alias_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "initialized.pt"
    checkpoint.write_bytes(b"fixture")
    accepted_stat = {"path": str(checkpoint), "bytes": len(b"fixture")}

    class FakeAdapter:
        def to(self, **_kwargs: Any) -> "FakeAdapter":
            return self

    class Mesh:
        def PositionAwareAdapter(self, **_kwargs: Any) -> FakeAdapter:
            return FakeAdapter()

    predecessor_phase = SimpleNamespace(
        stat_identity=lambda _path: accepted_stat,
        load_adapter_initializer_on_cuda=lambda *_args: None,
    )
    validated = {
        "predecessor": {
            "initialized_checkpoint": {"path": str(checkpoint)},
            "primary_mapping": [1] * 40,
        },
        "starting_accepted_stat": accepted_stat,
        "starting_manifest": {"manifest_sha256": "a" * 64},
    }
    monkeypatch.setattr(
        phase,
        "load_historical",
        lambda *_args: {
            "label": "initialized-primary-monotone",
            "step": 0,
            "mapping": "primary_monotone",
            "mapping_values": [1] * 40,
            "state_dict": {},
        },
    )
    adapter, observed = phase._fresh_adapter(
        {"validated": validated},
        {
            "mesh_adapter": Mesh(),
            "predecessor_phase": predecessor_phase,
            "roster_runtime": object(),
            "fit_probe": object(),
            "primary_capacity_adapter": object(),
        },
        SimpleNamespace(float32="float32"),
        arm=phase.CONTROL,
    )
    assert isinstance(adapter, FakeAdapter)
    assert observed == accepted_stat


def test_state_specs_and_serialized_raw_bounds_are_exact() -> None:
    def raw(arm: str) -> int:
        return sum(
            math.prod(shape) * (8 if dtype == "torch.int64" else 4)
            for shape, dtype in phase.state_specs(phase.DIMENSIONS, arm).values()
        )

    assert raw(phase.CONTROL) == 785_531_200
    assert raw(phase.TREATMENT) == 974_274_880
    assert phase.TREATMENT_PARAMETERS - phase.BASE_PARAMETERS == 47_185_920


def manifest(arm: str, changed: bool = False) -> dict[str, Any]:
    rows = [
        {
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "count": math.prod(shape),
            "native_sha256": f"{'b' if changed else 'a'}-{index}",
        }
        for index, (name, (shape, dtype)) in enumerate(
            sorted(phase.state_specs(phase.DIMENSIONS, arm).items())
        )
        if dtype == "torch.float32"
    ]
    return {
        "tensors": rows,
        "tensor_count": len(rows),
        "manifest_sha256": "changed" if changed else "start",
    }


def test_endpoint_change_proof_enforces_exact_capacity_additions() -> None:
    start = manifest(phase.CONTROL)
    control_proof = phase.endpoint_change_proof(
        start, manifest(phase.CONTROL, True), phase.CONTROL
    )
    assert control_proof["added_capacity_tensors"] == 0
    assert control_proof["base_tensors"] == 13
    treatment = manifest(phase.TREATMENT, True)
    assert (
        phase.endpoint_change_proof(start, treatment, phase.TREATMENT)[
            "added_capacity_tensors"
        ]
        == 2
    )
    next(row for row in treatment["tensors"] if row["name"] == "capacity_encoder")[
        "shape"
    ] = [40, 16384, 63]
    with pytest.raises(phase.TrainingPhaseError, match="structure"):
        phase.endpoint_change_proof(start, treatment, phase.TREATMENT)


def test_training_gradient_contract_records_no_full_gradient_hashes() -> None:
    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Parameter(torch.ones(2))
            self.capacity_encoder = torch.nn.Parameter(torch.ones(2))
            self.capacity_decoder = torch.nn.Parameter(torch.ones(2))

    adapter = Tiny()
    adapter.base.grad = torch.ones(2)
    adapter.capacity_encoder.grad = torch.zeros(2)
    adapter.capacity_decoder.grad = torch.ones(2)
    proof = phase.training_gradient_proof(
        adapter, torch, arm=phase.TREATMENT, first_update=True
    )
    assert proof["parameters"] == 3
    assert all(set(row) == {"name", "shape", "norm", "finite"} for row in proof["rows"])
    adapter.capacity_encoder.grad = torch.ones(2)
    phase.training_gradient_proof(
        adapter, torch, arm=phase.TREATMENT, first_update=False
    )
    adapter.capacity_encoder.grad = torch.zeros(2)
    with pytest.raises(phase.TrainingPhaseError, match="positive"):
        phase.training_gradient_proof(
            adapter, torch, arm=phase.TREATMENT, first_update=False
        )


def test_archive_inventory_and_writer_contract(tmp_path: Path) -> None:
    path = tmp_path / "endpoint.pt"
    records = {
        "data.pkl",
        ".format_version",
        ".storage_alignment",
        "byteorder",
        "version",
        ".data/serialization_id",
        *{f"data/{index}" for index in range(14)},
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(records):
            archive.writestr(f"endpoint/{name}", b"x")
    phase._validate_archive(path, 14)
    reviewed_torch = SimpleNamespace(
        __version__="2.7.0", save=torch.save, serialization=torch.serialization
    )
    written = tmp_path / "written.pt"
    size = phase._write_checkpoint(
        written,
        {"state_dict": {"value": torch.zeros(1)}},
        reviewed_torch,
        storage_count=1,
        tensor_bytes=4,
        maximum=1 << 20,
    )
    assert size == written.stat().st_size
    rejected = tmp_path / "rejected.pt"
    previously_frozen = tmp_path / "adapter-endpoint-fixed_primary_control-02048.pt"
    previously_frozen.write_bytes(b"accepted earlier-arm endpoint")
    with pytest.raises(phase.TrainingPhaseError, match="bound"):
        phase._write_checkpoint(
            rejected,
            {"state_dict": {"value": torch.zeros(1)}},
            reviewed_torch,
            storage_count=1,
            tensor_bytes=4,
            maximum=8,
        )
    assert not rejected.exists()
    assert previously_frozen.read_bytes() == b"accepted earlier-arm endpoint"
    assert "cleanup_partial_endpoints" not in PHASE_PATH.read_text()
    changed = SimpleNamespace(
        __version__="2.7.0",
        save=torch.save,
        serialization=SimpleNamespace(
            get_crc32_options=lambda: False,
            _get_storage_alignment=lambda: 64,
            _serialization_tls=SimpleNamespace(
                skip_data=False, materialize_fake_tensors=False
            ),
        ),
    )
    with pytest.raises(phase.TrainingPhaseError, match="serializer globals"):
        phase._write_checkpoint(
            tmp_path / "globals.pt",
            {"state_dict": {"value": torch.zeros(1)}},
            changed,
            storage_count=1,
            tensor_bytes=4,
            maximum=1 << 20,
        )


def test_execution_keeps_full_graph_through_adamw_step_and_never_hashes_gradients() -> (
    None
):
    tree = ast.parse(PHASE_PATH.read_text())
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    text = ast.unparse(execute)
    step = text[text.index("keepalive = measured.pop") :]
    assert (
        step.index("keepalive = measured.pop")
        < step.index("optimizer.step()")
        < step.index("keepalive = pre_clip = None")
    )
    backward = ast.unparse(
        next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward_backward"
        )
    )
    for required in (
        "cache_to_content",
        "_normalized_cache_mse",
        "retain_grad",
        "cross_entropy",
        "kl_div",
        "cache_gradient_norm",
    ):
        assert required in backward
    for required in (
        "teacher_forward_trace",
        "teacher_full_prefix_proof",
        "mapped_forward_trace",
        "mapped_suffix_only_proof",
        "teacher_forward_calls",
        "mapped_forward_calls",
        "source_mappings",
    ):
        assert required in backward
    gradient = ast.unparse(
        next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "training_gradient_proof"
        )
    )
    assert "sha256" not in gradient and ".cpu" not in gradient


def test_cpu_receipt_contract_and_source_only_policy_are_explicit() -> None:
    source = PHASE_PATH.read_text()
    assert '"unique_source_files_statted": UPDATES' in source
    assert '"tensor_values_loaded": 0' in source
    assert '"gpu_started": False' in source
    assert '"dev_source_values_loaded": False' in source
    assert '"historical_tensor_files_hashed": 0' in source
    assert '"new_endpoint_files_hashed": 2' in source
    assert "read_config_snapshot" in source and "load_module_bytes" in source


def test_actual_h2_cuda_emits_collector_valid_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    collector = load(
        HERE / "collect_training.py", "primary_capacity_collector_admission_test"
    )
    h2 = json.loads(
        (STUDY / "feasibility-source-contract-v2/protocol-h100-v1.json").read_text()
    )
    cuda = h2["cuda"]
    assert "external_owner_baseline" not in cuda
    outputs = iter(
        (
            f"{cuda['gpu_uuid']}, {cuda['protected_pid']}, 1024\n",
            f"{cuda['gpu_uuid']}, 61440, 98304\n",
        )
    )
    monkeypatch.setattr(
        phase.subprocess,
        "check_output",
        lambda *_args, **_kwargs: next(outputs),
    )
    monkeypatch.setattr(
        phase.Path,
        "read_text",
        lambda self: (
            "MemAvailable: 83886080 kB\n"
            if str(self) == "/proc/meminfo"
            else "VmRSS: 1024 kB\n"
        ),
    )
    monkeypatch.setattr(
        phase.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=64 << 30),
    )
    config = {
        "cuda": cuda,
        "output_root": str(tmp_path / "attempt-v1"),
        "tensor_budget": {"minimum_free_bytes": 34_039_169_664},
    }
    receipt = phase.admission_receipt(config)
    collector.validate_admission(receipt, 12345)
    assert receipt["processes"] == [
        {"pid": cuda["protected_pid"], "used_bytes": 1024 << 20}
    ]
    assert all(receipt[key] is False for key in phase.FLAGS)
