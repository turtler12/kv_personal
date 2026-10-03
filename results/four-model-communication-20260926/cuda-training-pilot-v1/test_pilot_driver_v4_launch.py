"""CPU-only closure, result, and lifecycle tests for the pilot driver."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import pilot_driver_v4 as pilot_driver

HERE = Path(__file__).resolve().parent


def _write(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": pilot_driver.sha(path), "bytes": path.stat().st_size}


def _case_sha(case: dict[str, Any]) -> str:
    import hashlib

    payload = json.dumps(case, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _capture(
    root: Path, prefix: str, count: int, selected_ids: set[str],
    *, fixed_ids: list[str] | None = None,
) -> tuple[Path, list[dict[str, Any]], list[Path]]:
    ids = list(fixed_ids or [])
    ids.extend(f"{prefix}-{index}" for index in range(len(ids), count))
    cases = [{"id": case_id, "document": f"document-{index}"} for index, case_id in enumerate(ids)]
    cases_path = _write(root / "cases.json", cases)
    index = []
    tensors = []
    for case in cases:
        case_sha = _case_sha(case)
        relative = f"tensors/{case_sha}.pt"
        tensor_sha = "0" * 64
        if case["id"] in selected_ids:
            tensor = _write(root / relative, f"tensor:{case['id']}".encode())
            tensor_sha = pilot_driver.sha(tensor)
            tensors.append(tensor)
        index.append(
            {
                "case_id": case["id"], "case_sha256": case_sha, "file": relative,
                "tensor_sha256": tensor_sha, "geometry": {}, "prefix_tokens": 1,
            }
        )
    _write(root / "config.json", {"capture": prefix})
    _write(root / "index.json", index)
    _write(root / "DONE.json", {"complete": True})
    return cases_path, index, tensors


def test_production_prerequisite_hashes_are_pinned() -> None:
    assert pilot_driver.BASE_PLAN_SHA == "094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda"
    assert pilot_driver.BASE_REVIEW_SHA == "9ce2b8fa5de3345f91a756cbc4684aca84aeecf174160fadd346092e69f9c13d"
    assert pilot_driver.BASE_DRIVER_SHA == "5f5ce8e3dcf3a86b4d8e2918a4ef64014866fb10248b95b73589c0a15f13c8e7"


@pytest.fixture
def protocol_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict[str, Any]]:
    monkeypatch.setattr(pilot_driver, "ROOT", Path("/"))
    monkeypatch.setattr(pilot_driver, "PILOT_ROOT", tmp_path / "pilot-root")

    core_path = _write(tmp_path / "execution-mesh_campaign.py", b"# frozen core\n")
    core = {"mesh_campaign.py": _binding(core_path)}
    base_plan = _write(
        tmp_path / "base-plan.json",
        {
            "schema": "counterfactual-cuda-fp32-plan/v1",
            "plan_sha256": "1" * 64,
            "training_allowed": False,
            "quality_certified": False,
            "bindings": {},
            "execution_files": core,
        },
    )
    base_review = _write(tmp_path / "base-review.json", {"verdict": "OKAY"})
    base_driver = _write(tmp_path / "base-driver.py", b"# prerequisite driver\n")
    monkeypatch.setattr(pilot_driver, "BASE_PLAN_SHA", pilot_driver.sha(base_plan))
    monkeypatch.setattr(pilot_driver, "BASE_REVIEW_SHA", pilot_driver.sha(base_review))
    monkeypatch.setattr(pilot_driver, "BASE_DRIVER_SHA", pilot_driver.sha(base_driver))

    release = _write(tmp_path / "release.json", {"gpu_lane_released": True})
    previous = _write(
        tmp_path / "prerequisite-review.json",
        {"verdict": "OKAY", "evaluation_valid": True, "quality_certified": False},
    )
    train_schedule_ids = [f"train-{index}" for index in range(1, 65)]
    train_selected = set(train_schedule_ids) | {"train-0"}
    dev_ids = list(pilot_driver.DEVELOPMENT_CASE_IDS)
    train_root, dev_root = tmp_path / "train-capture", tmp_path / "dev-capture"
    train_cases, _, train_tensors = _capture(train_root, "train", 1536, train_selected)
    dev_cases, _, dev_tensors = _capture(
        dev_root, "dev", 384, set(dev_ids), fixed_ids=dev_ids
    )
    schedule = _write(
        tmp_path / "schedule.json",
        {
            "schema": "cuda-training-pilot-schedule/v1",
            "cases": {**_binding(train_cases), "count": 1536},
            "development_cases": {**_binding(dev_cases), "count": 384},
            "schedule": [{"case_id": case_id} for case_id in train_schedule_ids],
            "evaluation_inventory": [{"case_id": case_id} for case_id in dev_ids],
        },
    )
    original_config = _write(tmp_path / "original-train-config.json", {"mse_weight": 0.02})
    metadata = [
        root / name for root in (train_root, dev_root)
        for name in ("config.json", "cases.json", "index.json", "DONE.json")
    ]
    inventory = _write(
        tmp_path / "source-inventory.json",
        {
            "schema": "cuda-training-pilot-partial-inputs/v1",
            "full_capture_copied": False,
            "groups": {
                "train": {
                    "metadata_cases": 1536, "staged_tensor_count": 65,
                    "complete_original_metadata_preserved": True,
                    "required_staged_case_ids": sorted(train_selected),
                },
                "dev": {
                    "metadata_cases": 384, "staged_tensor_count": 8,
                    "complete_original_metadata_preserved": True,
                    "required_staged_case_ids": sorted(dev_ids),
                },
            },
            "files": [
                _binding(path)
                for path in [
                    *metadata, *train_tensors, *dev_tensors, schedule, original_config,
                    previous, release,
                ]
            ],
        },
    )
    v4_paths = {
        "PLAN.md": "PLAN-v5.md", "pilot_driver.py": "pilot_driver_v4.py",
        "test_pilot_driver.py": "test_pilot_driver_v4.py",
        "pilot_runtime.py": "pilot_runtime_v2.py",
        "test_pilot_runtime.py": "test_pilot_runtime_v2.py",
        "launch_remote_v1.py": "launch_remote_v4.py",
    }
    code_files = {name: _binding(HERE / v4_paths.get(name, name)) for name in pilot_driver.CODE}
    bindings = {
        "base_plan": _binding(base_plan),
        "base_review": _binding(base_review),
        "base_driver": _binding(base_driver),
        "prerequisite_release": _binding(release),
        "prerequisite_review": _binding(previous),
        "source_inventory": _binding(inventory),
        "schedule_contract": _binding(schedule),
        "train_cases": _binding(train_cases),
        "dev_cases": _binding(dev_cases),
        "original_train_config": _binding(original_config),
    }
    protocol = {
        "schema": pilot_driver.SCHEMA,
        "training_allowed": True,
        "quality_certified": False,
        "promotion_allowed": False,
        "scientific_ablation": False,
        "network_allowed": False,
        "bindings": bindings,
        "code_files": code_files,
        "core_files": core,
        "output": str(pilot_driver.PILOT_ROOT / "cuda-v2"),
        "pilot": {
            "updates": 64, "quality_certified": False,
            "development_case_ids": dev_ids,
        },
        "arguments": {
            "manifest": str(tmp_path / "manifest.json"),
            "cases": str(train_cases),
            "source_capture": str(train_root),
            "dev_source_capture": str(dev_root),
            "checkpoint": str(tmp_path / "checkpoint.pt"),
            "max_new_tokens": 8,
            "target_capture": None,
            "dev_target_capture": None,
        },
    }
    protocol_path = _write(tmp_path / "protocol.json", protocol)
    review_path = _write(
        tmp_path / "launch-review.json",
        {
            "verdict": "OKAY",
            "protocol_file_sha256": pilot_driver.sha(protocol_path),
            "code_files": code_files,
            "core_files": core,
            "quality_certified": False,
        },
    )
    return protocol_path, review_path, protocol


def test_protocol_closure_and_prerequisite_pins_fail_closed(
    protocol_fixture: tuple[Path, Path, dict[str, Any]],
) -> None:
    protocol_path, review_path, protocol = protocol_fixture
    assert pilot_driver.validate(protocol_path, review_path) == protocol
    assert pilot_driver.BASE_PLAN_SHA == protocol["bindings"]["base_plan"]["sha256"]
    assert pilot_driver.BASE_REVIEW_SHA == protocol["bindings"]["base_review"]["sha256"]
    assert pilot_driver.BASE_DRIVER_SHA == protocol["bindings"]["base_driver"]["sha256"]

    changed = copy.deepcopy(protocol)
    changed["bindings"]["base_plan"] = changed["bindings"]["base_review"]
    _write(protocol_path, changed)
    with pytest.raises(ValueError, match="prerequisite"):
        pilot_driver.validate(protocol_path, None)

    _write(protocol_path, protocol)
    changed = copy.deepcopy(protocol)
    changed["code_files"].pop("test_pilot_driver.py")
    _write(protocol_path, changed)
    with pytest.raises(ValueError, match="closure"):
        pilot_driver.validate(protocol_path, None)

    _write(protocol_path, protocol)
    bound = Path(protocol["bindings"]["source_inventory"]["path"])
    inventory = json.loads(bound.read_text())
    inventory["files"].append(inventory["files"][0])
    _write(bound, inventory)
    protocol["bindings"]["source_inventory"] = _binding(bound)
    _write(protocol_path, protocol)
    with pytest.raises(ValueError, match="duplicate"):
        pilot_driver.validate(protocol_path, None)


def test_v3_accepts_only_fresh_cuda_v2_output(
    protocol_fixture: tuple[Path, Path, dict[str, Any]],
) -> None:
    protocol_path, _review_path, protocol = protocol_fixture
    assert protocol["output"].endswith("/cuda-v2")
    changed = copy.deepcopy(protocol)
    changed["output"] = str(pilot_driver.PILOT_ROOT / "cuda-v1")
    _write(protocol_path, changed)
    with pytest.raises(ValueError, match="output location"):
        pilot_driver.validate(protocol_path, None)


def test_sized_core_binding_is_revalidated_then_adapted_for_actual_frozen_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pilot_driver, "ROOT", tmp_path)
    records = {}
    for filename in sorted(pilot_driver.PILOT_CORE_FILES):
        value = 7 if filename == "mesh_campaign.py" else 1
        path = _write(tmp_path / filename, f"VALUE = {value}\n".encode())
        records[filename] = _binding(path)
    runtime_driver_path = (
        HERE.parent / "counterfactual-logit-diagnostic" / "runtime_driver.py"
    )
    original = pilot_driver.load("pilot_v4_actual_frozen_loader", runtime_driver_path)
    names = ("mesh_campaign",)
    try:
        with pytest.raises(original.DriverError, match="invalid binding"):
            original._load_bound_modules(names, {"mesh_campaign.py": records["mesh_campaign.py"]})
        loaded = pilot_driver._load_frozen_core(original, names, records)
        assert loaded["mesh_campaign"].VALUE == 7
        sys.modules.pop("mesh_campaign", None)
        changed = copy.deepcopy(records)
        changed["mesh_sender.py"]["bytes"] += 1
        with pytest.raises(ValueError, match="bound input changed"):
            pilot_driver._load_frozen_core(original, names, changed)
        missing = copy.deepcopy(records)
        missing.pop("mesh_sender.py")
        with pytest.raises(ValueError, match="binding set changed"):
            pilot_driver._load_frozen_core(original, names, missing)
    finally:
        sys.modules.pop("mesh_campaign", None)
        sys.modules.pop("pilot_v4_actual_frozen_loader", None)


def test_actual_thirteen_file_closure_validates_and_frozen_seven_import_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = HERE.parents[2]
    monkeypatch.setattr(pilot_driver, "ROOT", repo)
    manifest = json.loads((HERE / "core-files-v1.json").read_text())
    special = {
        "mesh_campaign.py": HERE.parent / "mps-qwen-phi-train-multiquery-v1-memory4"
        / "execution-mesh_campaign.py",
        "mesh_evaluation.py": HERE.parent / "mps-qwen-phi-memory-probe-v1"
        / "execution-mesh_evaluation.py",
        "mesh_sender.py": HERE.parent / "mps-qwen-phi-memory-probe-v1"
        / "execution-mesh_sender.py",
        "mesh_transport.py": HERE.parent / "mps-qwen-phi-train-v3"
        / "execution-mesh_transport.py",
    }
    source_root = repo / "research/router/research/real_kv_transfer"
    records = {
        filename: _binding(special.get(filename, source_root / filename))
        for filename in pilot_driver.PILOT_CORE_FILES
    }
    assert {
        name: (record["sha256"], record["bytes"])
        for name, record in records.items()
    } == {
        name: (record["sha256"], record["bytes"])
        for name, record in manifest.items()
    }
    runtime_driver = HERE.parent / "counterfactual-logit-diagnostic/runtime_driver.py"
    original = pilot_driver.load("pilot_v4_production_frozen_loader", runtime_driver)
    names = tuple(original.CORE_ORDER)
    assert names == (
        "mesh_architectures", "mesh_data", "mesh_manifest", "mesh_rendering",
        "mesh_adapter", "mesh_mixer", "mesh_campaign",
    )
    all_names = {filename.removesuffix(".py") for filename in pilot_driver.PILOT_CORE_FILES}
    saved = {name: sys.modules.pop(name) for name in all_names if name in sys.modules}
    try:
        loaded = pilot_driver._load_frozen_core(original, names, records)
        assert tuple(loaded) == names
        assert set(sys.modules).isdisjoint({
            "mesh_acceptance", "mesh_evaluation", "mesh_freeze", "mesh_receiver",
            "mesh_sender", "mesh_transport",
        })
    finally:
        for name in all_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        sys.modules.pop("pilot_v4_production_frozen_loader", None)


@pytest.mark.parametrize("mutation", ["missing", "replacement"])
def test_partial_source_inventory_rejects_rehashed_missing_or_extra_tensor(
    protocol_fixture: tuple[Path, Path, dict[str, Any]], mutation: str,
) -> None:
    protocol_path, _, protocol = protocol_fixture
    inventory_path = Path(protocol["bindings"]["source_inventory"]["path"])
    inventory = json.loads(inventory_path.read_text())
    tensor_index = next(
        index for index, record in enumerate(inventory["files"])
        if "/tensors/" in record["path"]
    )
    inventory["files"].pop(tensor_index)
    if mutation == "replacement":
        replacement = _write(inventory_path.parent / "unselected.pt", b"unselected")
        inventory["files"].append(_binding(replacement))
    _write(inventory_path, inventory)
    protocol["bindings"]["source_inventory"] = _binding(inventory_path)
    _write(protocol_path, protocol)
    with pytest.raises(ValueError, match="source"):
        pilot_driver.validate(protocol_path, None)


def test_capture_arguments_must_consume_the_bound_partial_inventory(
    protocol_fixture: tuple[Path, Path, dict[str, Any]],
) -> None:
    protocol_path, _, protocol = protocol_fixture
    protocol["arguments"]["cases"] = protocol["bindings"]["dev_cases"]["path"]
    _write(protocol_path, protocol)
    with pytest.raises(ValueError, match="capture case binding path"):
        pilot_driver.validate(protocol_path, None)


def test_runtime_plan_is_new_truthful_projection_without_mutating_parent(
    protocol_fixture: tuple[Path, Path, dict[str, Any]],
) -> None:
    _, _, protocol = protocol_fixture
    base = {
        "schema": "old-plan/v1",
        "plan_sha256": "a" * 64,
        "training_allowed": False,
        "quality_certified": False,
        "bindings": {"old": {"sha256": "b" * 64}},
        "execution_files": {"old.py": {"sha256": "c" * 64}},
        "max_new_tokens": 32,
        "source_capture": {"artifact_count": 64, "case_count": 32},
        "selection_path": "/old/selection.json",
        "tokenization_path": "/old/tokenization.json",
        "protocol_path": "/old/protocol.json",
    }
    original = copy.deepcopy(base)
    projected = pilot_driver.runtime_plan(base, protocol)
    assert base == original
    assert projected["schema"] == pilot_driver.SCHEMA + "/runtime"
    assert projected["training_allowed"] is True
    assert projected["parent_plan_sha256"] == original["plan_sha256"]
    assert projected["plan_sha256"] != original["plan_sha256"]
    assert projected["execution_files"] == protocol["core_files"]
    assert projected["bindings"]["schedule_helper"] == protocol["code_files"]["schedule_contract.py"]
    assert projected["schedule_contract"] == protocol["bindings"]["schedule_contract"]
    assert projected["max_new_tokens"] == 8
    assert projected["source_capture"] == {
        "schema": "cuda-training-pilot-staged-source/v1",
        "source_inventory": protocol["bindings"]["source_inventory"],
        "train_tensor_count": 65, "development_tensor_count": 8,
        "source_model_loaded": False,
    }
    assert projected["inherited_diagnostic_metadata"] == {
        "source_capture": original["source_capture"], "max_new_tokens": 32,
        "selection_path": "/old/selection.json",
        "tokenization_path": "/old/tokenization.json",
        "protocol_path": "/old/protocol.json",
    }
    assert not any(key in projected for key in ("selection_path", "tokenization_path", "protocol_path"))


def test_arguments_convert_only_paths_and_use_fresh_output(
    protocol_fixture: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    _, _, protocol = protocol_fixture
    namespace = pilot_driver.arguments(protocol, tmp_path / "run")
    for key in ("manifest", "cases", "source_capture", "dev_source_capture", "checkpoint"):
        assert isinstance(getattr(namespace, key), Path)
    assert namespace.target_capture is None and namespace.dev_target_capture is None
    assert namespace.output == tmp_path / "run/training"
    assert protocol["arguments"]["cases"] == str(Path(namespace.cases))


def _runtime_result(output: Path) -> dict[str, Any]:
    training = output / "training"
    training.mkdir(parents=True, exist_ok=True)
    rows_path = _write(training / "training.jsonl", "".join(json.dumps({"step": i}) + "\n" for i in range(1, 65)).encode())
    initial_path = _write(training / "initial.pt", b"initial checkpoint")
    checkpoint = _write(training / "step-00064.pt", b"checkpoint")
    rows = {
        "path": str(rows_path.resolve()), "sha256": pilot_driver.sha(rows_path),
        "bytes": rows_path.stat().st_size, "rows": 64, "loss_first": 1.0,
        "loss_last": 0.9, "grad_norm_min": 0.1, "grad_norm_max": 1.0,
    }
    query_objective = {
        "schema": "mesh-equal-query-mean/v1", "queries_per_prefix": 8,
        "query_reduction": "equal_query_mean", "prefix_mse_applications_per_step": 1,
        "mapped_graph_recomputed_per_query": True,
        "online_teacher_recomputed_per_query": True,
    }
    parent_sha256 = pilot_driver.PARENT_CHECKPOINT_SHA
    initial_manifest = {"manifest_sha256": "c" * 64, "tensor_count": 1, "tensors": []}
    endpoint_manifest = {"manifest_sha256": "d" * 64, "tensor_count": 1, "tensors": []}
    initial = {
        "path": str(initial_path.resolve()), "sha256": pilot_driver.sha(initial_path),
        "bytes": initial_path.stat().st_size, "step": 0,
        "state_manifest": initial_manifest, "parent_checkpoint_sha256": parent_sha256,
        "query_objective": query_objective, "mse_weight": 0.02,
    }
    endpoint = {
        "path": str(checkpoint.resolve()), "sha256": pilot_driver.sha(checkpoint),
        "bytes": checkpoint.stat().st_size, "step": 64,
        "state_manifest": endpoint_manifest, "parent_checkpoint_sha256": parent_sha256,
        "query_objective": query_objective, "mse_weight": 0.02,
    }
    case_ids = list(pilot_driver.DEVELOPMENT_CASE_IDS)
    smokes = []
    for step in (0, 64):
        smoke_rows = _write(
            training / f"dev-step-{step:05d}.jsonl",
            "".join(json.dumps({"case_id": case_id}) + "\n" for case_id in case_ids).encode(),
        )
        smoke_summary = _write(
            training / f"dev-step-{step:05d}-summary.json",
            {
                "pilot_subset_only": True, "pilot_development_case_ids": case_ids,
                "quality_certified": False, "promotion_allowed": False,
            },
        )
        smokes.append(
            {
                "step": step, "case_ids": case_ids,
                "rows": {
                    "path": str(smoke_rows.resolve()), "sha256": pilot_driver.sha(smoke_rows),
                    "bytes": smoke_rows.stat().st_size, "count": 8,
                },
                "summary": {
                    "path": str(smoke_summary.resolve()),
                    "sha256": pilot_driver.sha(smoke_summary),
                    "bytes": smoke_summary.stat().st_size,
                },
                "subset_only": True, "development_screen": False,
                "qualification_allowed": False,
            }
        )
    evidence = {
        "schema": "cuda-training-pilot-runtime/v2", "execution_only": True,
        "scientific_ablation": False, "optimizer_resume": False,
        "optimizer_initialization": {"fresh": True}, "warm_start_step": 4608,
        "updates": 64, "mse_weight": 0.02, "coefficient_basis_dtype": "float16",
        "execution_dtype": "float32", "adapter_dtype": "float32",
        "checkpoint_storage": {}, "arguments": {"development_case_ids": case_ids},
        "coefficient_manifest": {}, "initial_adapter_manifest": initial_manifest,
        "forward_domain": {
            "cached_gradient_calls": 218, "mapped_training_calls": 218,
            "teacher_training_calls": 218, "cache_connected_tensors": 13952,
            "cache_total_tensors": 13952,
        },
        "development_evaluations": 2, "update_memory_events": 64,
        "best_checkpoint_usable": False, "observed_schedule": [{}] * 64,
        "observed_schedule_sha256": "e" * 64, "query_objectives": 218,
        "schedule_contract_sha256": "f" * 64, "training_rows": rows,
        "initial_checkpoint": initial, "endpoint_checkpoint": endpoint,
        "smoke_evaluations": smokes, "quality_certified": False,
        "promotion_allowed": False, "training_ablation_allowed": False,
    }
    evidence_path = _write(output / "pilot-runtime-evidence.json", evidence)
    return {
        "schema": "cuda-training-pilot-runtime/v2/result",
        "evidence": str(evidence_path.resolve()),
        "evidence_sha256": pilot_driver.sha(evidence_path),
        "training_rows_sha256": rows["sha256"],
        "initial_checkpoint_sha256": initial["sha256"],
        "endpoint_checkpoint_sha256": endpoint["sha256"],
        "final_cleanup": {
            "event": "final_cleanup", "strict_zero_required": True,
            "allocated_after_cublas_clear": 0,
        },
        "quality_certified": False, "promotion_allowed": False,
        "training_ablation_allowed": False,
    }


def test_validate_result_accepts_producer_shape_and_rejects_artifact_or_cleanup_change(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    result = _runtime_result(output)
    pilot_driver.validate_result(result, output)

    rows = output / "training/training.jsonl"
    rows.write_text(rows.read_text() + "{}\n")
    with pytest.raises(ValueError, match="binding"):
        pilot_driver.validate_result(result, output)
    rows.write_text("".join(json.dumps({"step": i}) + "\n" for i in range(1, 65)))

    initial = output / "training/initial.pt"
    initial.write_bytes(b"changed")
    with pytest.raises(ValueError, match="binding"):
        pilot_driver.validate_result(result, output)
    initial.write_bytes(b"initial checkpoint")

    checkpoint = output / "training/step-00064.pt"
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="binding"):
        pilot_driver.validate_result(result, output)
    checkpoint.write_bytes(b"checkpoint")

    changed = copy.deepcopy(result)
    changed["final_cleanup"]["allocated_after_cublas_clear"] = 1
    with pytest.raises(ValueError, match="cleanup"):
        pilot_driver.validate_result(changed, output)


@pytest.mark.parametrize(
    "mutation", ["initial_manifest", "endpoint_manifest", "smoke_flag", "smoke_case", "smoke_summary"]
)
def test_validate_result_rejects_checkpoint_or_smoke_evidence_tampering(
    tmp_path: Path, mutation: str,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    result = _runtime_result(output)
    evidence_path = output / "pilot-runtime-evidence.json"
    evidence = json.loads(evidence_path.read_text())
    if mutation == "initial_manifest":
        evidence["initial_checkpoint"]["state_manifest"] = {"manifest_sha256": "0" * 64}
    elif mutation == "endpoint_manifest":
        evidence["endpoint_checkpoint"]["state_manifest"] = evidence["initial_checkpoint"]["state_manifest"]
    elif mutation == "smoke_flag":
        evidence["smoke_evaluations"][0]["qualification_allowed"] = True
    elif mutation == "smoke_case":
        path = output / "training/dev-step-00000.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["case_id"] = "wrong-case"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        evidence["smoke_evaluations"][0]["rows"].update(
            sha256=pilot_driver.sha(path), bytes=path.stat().st_size
        )
    else:
        path = output / "training/dev-step-00064-summary.json"
        summary = json.loads(path.read_text())
        summary["pilot_subset_only"] = False
        _write(path, summary)
        evidence["smoke_evaluations"][1]["summary"].update(
            sha256=pilot_driver.sha(path), bytes=path.stat().st_size
        )
    _write(evidence_path, evidence)
    result["evidence_sha256"] = pilot_driver.sha(evidence_path)
    with pytest.raises(ValueError):
        pilot_driver.validate_result(result, output)


def test_validate_result_rejects_synchronized_row_or_checkpoint_tampering(tmp_path: Path) -> None:
    output = tmp_path / "output"
    output.mkdir()
    result = _runtime_result(output)
    evidence_path = output / "pilot-runtime-evidence.json"
    evidence = json.loads(evidence_path.read_text())

    rows = output / "training/training.jsonl"
    original_rows = rows.read_bytes()
    rows.write_text(rows.read_text() + "{}\n")
    result["training_rows_sha256"] = pilot_driver.sha(rows)
    result["evidence_sha256"] = pilot_driver.sha(evidence_path)
    with pytest.raises(ValueError):
        pilot_driver.validate_result(result, output)

    rows.write_bytes(original_rows)
    checkpoint = output / "training/step-00064.pt"
    checkpoint.write_bytes(b"changed")
    result["training_rows_sha256"] = pilot_driver.sha(rows)
    result["endpoint_checkpoint_sha256"] = pilot_driver.sha(checkpoint)
    assert evidence["endpoint_checkpoint"]["sha256"] != result["endpoint_checkpoint_sha256"]
    with pytest.raises(ValueError):
        pilot_driver.validate_result(result, output)

    checkpoint.write_bytes(b"checkpoint")
    result["endpoint_checkpoint_sha256"] = pilot_driver.sha(checkpoint)
    evidence["training_rows"]["sha256"] = "0" * 64
    _write(evidence_path, evidence)
    result["evidence_sha256"] = pilot_driver.sha(evidence_path)
    with pytest.raises(ValueError, match="crosslink"):
        pilot_driver.validate_result(result, output)


class _Lock:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _run_protocol(tmp_path: Path) -> tuple[dict[str, Any], Path, Path]:
    cases = _write(tmp_path / "cases.json", [])
    runtime_file = _write(tmp_path / "runtime.py", b"# fake runtime\n")
    base_plan = _write(tmp_path / "base-plan.json", {})
    base_review = _write(tmp_path / "base-review.json", {})
    protocol_path = _write(tmp_path / "protocol.json", {})
    review_path = _write(tmp_path / "review.json", {})
    protocol = {
        "output": str(tmp_path / "run"),
        "bindings": {
            "base_driver": _binding(base_plan), "base_plan": _binding(base_plan),
            "base_review": _binding(base_review), "schedule_contract": _binding(cases),
            "source_inventory": _binding(cases),
        },
        "code_files": {"pilot_runtime.py": _binding(runtime_file), "schedule_contract.py": _binding(runtime_file)},
        "core_files": {}, "pilot": {},
        "arguments": {
            "manifest": str(tmp_path / "manifest.json"), "cases": str(cases),
            "source_capture": str(tmp_path / "source"),
            "dev_source_capture": str(tmp_path / "dev"),
            "checkpoint": str(tmp_path / "checkpoint.pt"),
            "max_new_tokens": 8,
            "target_capture": None, "dev_target_capture": None,
        },
    }
    return protocol, protocol_path, review_path


@pytest.mark.parametrize("fail", [False, True])
def test_run_pipeline_writes_terminal_state_and_always_releases_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool,
) -> None:
    protocol, protocol_path, review_path = _run_protocol(tmp_path)
    lock = _Lock()
    original = SimpleNamespace(
        _acquire_lock=lambda _plan: lock,
        _load_bound_modules=lambda *_args: {"mesh_campaign": object()},
        CORE_ORDER=(),
    )
    device = SimpleNamespace(
        admission=lambda *_args, **_kwargs: {"accepted": True},
        configure_torch=lambda _plan: {"deterministic": True},
        _validate_runtime_views=lambda _plan: ({}, {}),
    )
    base = SimpleNamespace(
        _validated_context=lambda *_args: (None, {"plan_sha256": "a" * 64, "bindings": {}, "execution_files": {}}, None, original, device)
    )

    class Runtime:
        @staticmethod
        def run_pilot(output: Path, *_args: Any) -> dict[str, Any]:
            if fail:
                raise RuntimeError("synthetic runtime failure")
            result = _runtime_result(output)
            _write(output / "cuda-memory.jsonl", b"{}\n")
            return result

    monkeypatch.setattr(pilot_driver, "validate", lambda *_args: protocol)
    monkeypatch.setattr(pilot_driver, "load", lambda name, _path: base if name == "pilot_prerequisite_driver" else Runtime)
    monkeypatch.setattr(
        pilot_driver, "_load_frozen_core", lambda *_args: {"mesh_campaign": object()}
    )
    if fail:
        with pytest.raises(RuntimeError, match="synthetic"):
            pilot_driver.run(protocol_path, review_path)
        assert (Path(protocol["output"]) / "FAILED.json").is_file()
        assert not (Path(protocol["output"]) / "DONE.json").exists()
    else:
        pilot_driver.run(protocol_path, review_path)
        assert (Path(protocol["output"]) / "DONE.json").is_file()
        assert not (Path(protocol["output"]) / "FAILED.json").exists()
    assert lock.closed is True


def test_v3_launcher_routes_only_reviewed_v3_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import launch_remote_v4 as launcher

    assert str(launcher.PLAN).endswith('/plan-v4/protocol.json')
    assert str(launcher.REVIEW).endswith('/plan-v4/launch-review.json')
    protocol = _write(tmp_path / 'plan-v4/protocol.json', {'revision': 3})
    review = _write(tmp_path / 'plan-v4/launch-review.json', {
        'launcher_sha256': launcher.sha(Path(launcher.__file__)),
        'protocol_file_sha256': launcher.sha(protocol),
    })
    monkeypatch.setattr(launcher, 'ROOT', tmp_path)
    monkeypatch.setattr(launcher, 'PLAN', protocol)
    monkeypatch.setattr(launcher, 'REVIEW', review)
    spawned: list[list[str]] = []

    def launch(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        spawned.append(command)
        return SimpleNamespace(pid=123456)

    monkeypatch.setattr(launcher.subprocess, 'Popen', launch)
    monkeypatch.setattr(launcher.sys, 'argv', [launcher.__file__,
        '--protocol-sha256', launcher.sha(protocol),
        '--review-sha256', launcher.sha(review)])
    launcher.main()
    dispatched = json.loads((tmp_path / 'cuda-v2-dispatch.json').read_text())
    assert dispatched['command'] == [launcher.PYTHON, '-u',
        str(tmp_path / 'code-v4/pilot_driver_v4.py'), '--protocol', str(protocol),
        '--review', str(review)]
    assert dispatched['quality_certified'] is False
    assert len(spawned) == 1
    assert spawned[0][2] == str(Path(launcher.__file__).resolve())
    assert '--monitor' in spawned[0]
    assert json.loads(capsys.readouterr().out)['monitor_pid'] == 123456


@pytest.mark.parametrize('mutation', [
    'missing', 'partial', 'zero', 'bool', 'calls', 'odd', 'too_few', 'old_schema',
])
def test_v2_result_rejects_incomplete_cache_gradient_evidence(
    tmp_path: Path, mutation: str
) -> None:
    output = tmp_path / 'output'
    output.mkdir()
    result = _runtime_result(output)
    path = output / 'pilot-runtime-evidence.json'
    evidence = json.loads(path.read_text())
    domain = evidence['forward_domain']
    if mutation == 'missing':
        del evidence['forward_domain']
    elif mutation == 'partial':
        domain['cache_connected_tensors'] -= 1
    elif mutation == 'zero':
        domain['cache_connected_tensors'] = domain['cache_total_tensors'] = 0
    elif mutation == 'bool':
        domain['cache_connected_tensors'] = True
    elif mutation == 'calls':
        domain['cached_gradient_calls'] = 217
    elif mutation == 'odd':
        domain['cache_connected_tensors'] = domain['cache_total_tensors'] = 13951
    elif mutation == 'too_few':
        domain['cache_connected_tensors'] = domain['cache_total_tensors'] = 2
    else:
        evidence['schema'] = 'cuda-training-pilot-runtime/v1'
    _write(path, evidence)
    result['evidence_sha256'] = pilot_driver.sha(path)
    with pytest.raises(ValueError):
        pilot_driver.validate_result(result, output)
