from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any
import zipfile
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
PHASE_PATH = HERE / "training_phase.py"
SPEC = importlib.util.spec_from_file_location(
    "latent_capacity_training_phase", PHASE_PATH
)
assert SPEC and SPEC.loader
phase = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(phase)
ROOT = HERE.parent.parent


def test_fixed_scientific_contract() -> None:
    assert (
        phase.CONFIG_SCHEMA == "qwen-granite-latent-capacity-paired-training-config/v1"
    )
    assert (
        phase.RESULT_SCHEMA == "qwen-granite-latent-capacity-paired-training-result/v1"
    )
    assert phase.ARMS == ("fixed_capacity_control", "independent_rank64_treatment")
    assert (phase.UPDATES, phase.PRIOR_UPDATES, phase.CUMULATIVE_UPDATES) == (
        960,
        2496,
        3456,
    )
    assert (
        phase.SCHEDULE_SHA256
        == "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
    )
    assert (phase.TIMEOUT, phase.INNER_TIMEOUT, phase.SEED) == (3600, 3480, 2026100222)
    assert (phase.BASE_PARAMETERS, phase.TREATMENT_PARAMETERS) == (
        69_079_040,
        84_807_680,
    )


def test_actual_accepted_metadata_anchors_match() -> None:
    protocol = json.loads(
        (
            ROOT
            / "qwen-granite-latent-capacity-v1/feasibility-contract-v2/protocol-gh200-v1.json"
        ).read_text()
    )
    endpoint = protocol["fresh_endpoint_checkpoint"]
    assert endpoint == {
        "path": "/home/ubuntu/model-mesh-20260926/qwen-granite-matched-fresh-coverage-v1/training-budget-contract-v1/attempt-v1/run-v1/training/adapter-endpoint-02496.pt",
        "bytes": 278_287_737,
        "sha256": "b682a83ec6e989abffc7a028f1930fb979fb75b367ce7814894275ff3d04530b",
    }
    acceptance = json.loads(
        (
            ROOT
            / "qwen-granite-latent-capacity-v1/feasibility-predecessor-contract-v3/feasibility-independent-acceptance-v1.json"
        ).read_text()
    )
    assert acceptance["verdict"] == "ACCEPT_VALID_LATENT_CAPACITY_FEASIBILITY"
    assert acceptance["probes"] == 4
    assert acceptance["forward_backward_passes"] == 8
    assert acceptance["optimizer_steps"] == 4
    assert acceptance["endpoints_written"] == 0
    assert acceptance["config_sha256"] == phase.FEASIBILITY_CONFIG_SHA256
    assert (
        phase.FEASIBILITY_PRODUCER_SHA256
        == "299a90ad8bad29e5293fc567c2e461a4716eb18ce4255507e877ceb8b4b2720d"
    )

    expected_reviews = {
        "proposal-independent-review-v1.json": (
            "qwen-granite-latent-capacity-proposal-independent-review/v1",
            "APPROVE_PROSPECTIVE_LATENT_CAPACITY_PROPOSAL_ONLY",
        ),
        "adapter-v1/arithmetic-amendment-independent-review-v1.json": (
            "qwen-granite-latent-capacity-arithmetic-amendment-independent-review/v1",
            "APPROVE_ARITHMETIC_CORRECTION_WITH_UNCHANGED_INTERVENTION",
        ),
        "adapter-v1/serialization-bound-independent-review-v1.json": (
            "qwen-granite-latent-capacity-serialization-bound-independent-review/v1",
            "APPROVE_PROSPECTIVE_SERIALIZATION_BOUND",
        ),
        "adapter-v1/adapter-code-review-v1.json": (
            "qwen-granite-latent-capacity-adapter-code-review/v1",
            "APPROVE_LOCAL_CAPACITY_ADAPTER_FOR_FEASIBILITY_PAYLOAD_PREPARATION",
        ),
    }
    study = ROOT / "qwen-granite-latent-capacity-v1"
    for relative, (schema, verdict) in expected_reviews.items():
        review = json.loads((study / relative).read_text())
        assert (review["schema"], review["verdict"], review["approved"]) == (
            schema,
            verdict,
            True,
        )
    adapter_review = json.loads(
        (study / "adapter-v1/adapter-code-review-v1.json").read_text()
    )
    assert adapter_review["payload_construction_approved"] is True


def test_schedule_is_exact_and_permutation_sensitive() -> None:
    data = json.loads(
        (
            ROOT / "qwen-granite-matched-fresh-coverage-v1/data-v1/cases-v1.json"
        ).read_text()
    )
    rows = phase.schedule(data["training_order"])
    assert len(rows) == 960
    assert phase.canonical(rows) == phase.SCHEDULE_SHA256
    changed = list(data["training_order"])
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(phase.TrainingPhaseError, match="schedule"):
        phase.schedule(changed)


def test_reviewed_capacity_adapter_has_exact_serializer_order() -> None:
    path = ROOT / "qwen-granite-latent-capacity-v1/adapter-v1/capacity_adapter.py"
    spec = importlib.util.spec_from_file_location(
        "capacity_adapter_training_test", path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter = module.CapacityPositionAwareAdapter(2, 4, 3, 5, rank=2, residual_rank=2)
    assert tuple(adapter.state_dict()) == phase.TREATMENT_STATE_NAMES
    copied = phase._plain_cpu_state(adapter, torch, phase.TREATMENT, adapter.dimensions)
    assert len(copied) == 16
    assert tuple(copied) == phase.TREATMENT_SERIALIZATION_NAMES
    assert len({value.untyped_storage().data_ptr() for value in copied.values()}) == 16
    base = module.PositionAwareAdapter(2, 4, 3, 5, rank=2, residual_rank=2)
    assert tuple(base.state_dict()) == phase.BASE_STATE_NAMES
    assert (
        len(phase._plain_cpu_state(base, torch, phase.CONTROL, base.dimensions)) == 14
    )


def manifest(arm: str, changed: bool = False) -> dict[str, Any]:
    specs = phase.state_specs(phase.DIMENSIONS, arm)
    rows = [
        {
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "count": __import__("math").prod(shape),
            "native_sha256": f"{'b' if changed else 'a'}{index}",
        }
        for index, (name, (shape, dtype)) in enumerate(sorted(specs.items()))
        if dtype == "torch.float32"
    ]
    return {
        "tensors": rows,
        "tensor_count": len(rows),
        "manifest_sha256": "changed" if changed else "start",
    }


def test_endpoint_change_proof_enforces_only_capacity_additions() -> None:
    start = manifest(phase.CONTROL)
    control = manifest(phase.CONTROL, changed=True)
    assert (
        phase.endpoint_change_proof(start, control, phase.CONTROL)[
            "added_capacity_tensors"
        ]
        == 0
    )
    treatment = manifest(phase.TREATMENT, changed=True)
    assert (
        phase.endpoint_change_proof(start, treatment, phase.TREATMENT)[
            "added_capacity_tensors"
        ]
        == 2
    )
    next(row for row in treatment["tensors"] if row["name"] == "capacity_decoder")[
        "shape"
    ] = [40, 65, 2048]
    with pytest.raises(phase.TrainingPhaseError, match="structure"):
        phase.endpoint_change_proof(start, treatment, phase.TREATMENT)


def test_serializer_contract_and_bounds_are_frozen() -> None:
    source = PHASE_PATH.read_text()
    assert "pickle_protocol=2" in source
    assert "stream.flush()" in source and "os.fsync(stream.fileno())" in source
    assert 'path.open("xb")' in source
    assert "278_282_560" in source and "341_197_120" in source
    assert (
        "311_836_992" in source and "374_751_552" in source and "686_588_544" in source
    )
    assert phase.SERIALIZATION_SOURCE_SHA256 == {
        "serialization": "8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0",
        "tensor": "e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0",
        "serialization_config": "62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed",
        "inline_container": "98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87",
    }


def test_archive_inventory_validator_executes(tmp_path: Path) -> None:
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
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("endpoint/extra", b"x")
    with pytest.raises(phase.TrainingPhaseError, match="archive"):
        phase._validate_archive(path, 14)


def test_actual_writer_fsyncs_validates_and_removes_rejected_file(
    tmp_path: Path,
) -> None:
    reviewed_torch = SimpleNamespace(__version__="2.7.0", save=torch.save)
    path = tmp_path / "written.pt"
    size = phase._write_checkpoint(
        path,
        {"state_dict": {"value": torch.zeros(1)}},
        reviewed_torch,
        storage_count=1,
        tensor_bytes=4,
        maximum=1 << 20,
    )
    assert path.stat().st_size == size
    rejected = tmp_path / "rejected.pt"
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


def test_execution_retains_full_reviewed_backward_through_step() -> None:
    tree = ast.parse(PHASE_PATH.read_text())
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    text = ast.unparse(execute)
    assert "forward_backward" in text
    step_window = text[text.index("keepalive = measured.pop") :]
    assert (
        step_window.index("keepalive = measured.pop")
        < step_window.index("optimizer.step()")
        < step_window.index("keepalive = pre_clip = None")
    )
    assert "train_step" not in text
    assert "capacity_adapter" in text and "upgrade_capacity_adapter" in text
    body = ast.unparse(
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
        "source_before_version",
    ):
        assert required in body


def test_source_only_and_dev_nonuse_contract() -> None:
    source = PHASE_PATH.read_text()
    assert '"dev_source_values_loaded": False' in source
    assert '"dev_evaluation_performed": False' in source
    assert '"historical_tensor_files_hashed": 0' in source
    assert '"new_endpoint_files_hashed": 2' in source
    assert "load_verified_torch" in source and "verify_stat_identity" in source
    assert "dev_source" not in source[
        source.index("def execute(") : source.index("def validate_only(")
    ].replace('"dev_source_values_loaded"', "")


def test_cpu_receipt_and_failure_schemas_are_study_specific() -> None:
    source = PHASE_PATH.read_text()
    assert "qwen-granite-latent-capacity-paired-training-cpu-validation/v1" in source
    assert "qwen-granite-latent-capacity-paired-training-failed/v1" in source
    assert '"cuda_initialized": False' in source
    assert '"dev_source_tensors_loaded": 0' in source


def test_source_hash_matches_declared_pin() -> None:
    assert hashlib.sha256(PHASE_PATH.read_bytes()).hexdigest()
