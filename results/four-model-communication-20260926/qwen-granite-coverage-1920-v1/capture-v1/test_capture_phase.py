from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


capture = load(HERE / "capture_phase.py", "qwen_coverage_1920_capture_tested")


def file_binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": capture.sha256(path)}


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True))


def config(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    freezer = load(
        STUDY / "freeze_data_reservation_retry.py", f"freezer_{tmp_path.name}"
    )
    freezer_tests = load(
        STUDY / "test_freeze_data_reservation_retry.py",
        f"freezer_tests_{tmp_path.name}",
    )
    paths = freezer_tests.accepted_fixture(tmp_path, freezer)
    # The freezer fixture deliberately exercises only the metadata-selection
    # contract.  Capture additionally requires the exact Qwen prefix-ID digest
    # emitted by the real renderer, so enrich the synthetic rows before the
    # freezer validates and binds them.
    audit = json.loads(paths["audit_path"].read_text())
    for row in [
        *audit["candidate_training_cases"],
        *audit["candidate_validation_cases"],
    ]:
        prefix_tokens = row["render_checks"]["qwen3"]["prefix_tokens"]
        prefix_ids = list(range(prefix_tokens))
        row["render_checks"]["qwen3"]["prefix_ids"] = {
            "count": prefix_tokens,
            "sha256": capture.canonical(prefix_ids),
        }
    audit["payload_sha256"] = capture.canonical(
        {key: value for key, value in audit.items() if key != "payload_sha256"}
    )
    write(paths["audit_path"], audit)
    acceptance = json.loads(paths["audit_acceptance_path"].read_text())
    acceptance["data_audit"] = freezer.binding(paths["audit_path"])
    write(paths["audit_acceptance_path"], acceptance)
    data, construction, exclusions, readiness = freezer.build(**paths)
    frozen = tmp_path / "data-v1"
    frozen.mkdir()
    for name, value in (
        ("cases-v1.json", data),
        ("data-construction-v1.json", construction),
        ("exclusions-v1.json", exclusions),
        ("data-readiness-v1.json", readiness),
    ):
        write(frozen / name, value)
    prior = STUDY.parent / "qwen-granite-generalization-v1"
    code = {
        "driver": file_binding(HERE / "capture_phase.py"),
        "launcher": file_binding(HERE / "test_capture_phase.py"),
        "collector": file_binding(HERE / "test_capture_phase.py"),
    }
    raw = data["projected_source_capture_raw_bytes"]
    source_serialized = math.ceil(raw * 1.10) + capture.TOTAL_CASES * (2 << 20)
    cfg = {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100222,
        "base_driver": file_binding(prior / "eval_phase.py"),
        "base_config": file_binding(prior / "protocol-gh200-v1.json"),
        "data": file_binding(frozen / "cases-v1.json"),
        "data_readiness": file_binding(frozen / "data-readiness-v1.json"),
        "data_construction": file_binding(frozen / "data-construction-v1.json"),
        "exclusions": file_binding(frozen / "exclusions-v1.json"),
        "data_audit": file_binding(paths["audit_path"]),
        "data_audit_acceptance": file_binding(paths["audit_acceptance_path"]),
        "preparer_review": file_binding(paths["preparer_review_path"]),
        "dependency_bindings": file_binding(paths["dependencies_path"]),
        "exclusion_registry": file_binding(paths["registry_path"]),
        "plan": file_binding(STUDY / "PLAN.md"),
        "prospective_inputs": file_binding(STUDY / "prospective-inputs-v1.json"),
        "plan_approval": file_binding(STUDY / "prospective-plan-review-v1.json"),
        "code": code,
        "cuda": copy.deepcopy(capture.CUDA),
        "lock": copy.deepcopy(capture.LOCK),
        "output_root": capture.OUTPUT_ROOT,
        "timeout_seconds": capture.TIMEOUT,
        "inner_timeout_seconds": capture.INNER_TIMEOUT,
        "model": copy.deepcopy(capture.MODEL),
        "capture": {
            **capture.CAPTURE_FIXED,
            "total_source_tokens": data["source_prefix_tokens_total"],
            "total_raw_bytes": raw,
            "new_source_tokens": data["source_prefix_tokens_total"],
            "new_raw_bytes": raw,
        },
        "tensor_budget": {
            "source_files": capture.TOTAL_CASES,
            "source_raw_bytes": raw,
            "source_serialized_bytes_maximum": source_serialized,
            "study_serialized_bytes_maximum": data["storage_projection"]["serialized_tensor_bytes_upper_bound"],
            "minimum_free_bytes": data["storage_projection"]["minimum_free_bytes"],
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": copy.deepcopy(capture.FLAGS),
    }
    return cfg, data


def test_synthetic_freezer_output_has_exact_capture_arithmetic(tmp_path: Path) -> None:
    cfg, data = config(tmp_path)
    by_id, ordered = capture._rows(data, cfg)
    assert len(by_id) == len(ordered) == 1984
    assert ordered[:1920] == [row["case_id"] for row in data["training_order"]]
    assert ordered[1920:] == data["validation_ids"]
    assert cfg["capture"]["total_raw_bytes"] == cfg["capture"]["total_source_tokens"] * 36 * 2048 * 4


def test_load_inputs_replays_freezer_and_acceptance_lineage(tmp_path: Path) -> None:
    cfg, _ = config(tmp_path)
    values = capture.load_inputs(cfg)
    assert len(values["ordered_ids"]) == 1984
    assert values["data_readiness"]["verdict"] == "PASS_FROZEN_QWEN_GRANITE_COVERAGE_1920_DATA"
    assert values["data_audit_acceptance"]["approved"] is True
    assert (
        values["data_audit_acceptance"]["schema"]
        == capture.AUDIT_ACCEPTANCE_SCHEMA
    )
    assert (
        values["data"]["reservation_retry"]["reservation_semantics"]
        == capture.RESERVATION_SEMANTICS
    )
    assert values["plan_approval"]["gpu_execution_approved"] is False


def test_reservation_retry_lineage_rejects_coordinated_drift(tmp_path: Path) -> None:
    cfg, _ = config(tmp_path)
    values = {
        name: json.loads(Path(cfg[name]["path"]).read_text())
        for name in (
            "data",
            "data_readiness",
            "data_construction",
            "exclusions",
            "data_audit",
            "data_audit_acceptance",
            "dependency_bindings",
            "preparer_review",
        )
    }
    lineage = values["dependency_bindings"]["reservation_retry_lineage"]
    lineage["predecessor_failure"]["sha256"] = "0" * 64
    values["data_audit"]["reservation_retry_lineage"] = copy.deepcopy(lineage)
    values["data_audit_acceptance"]["reservation_retry_lineage"] = copy.deepcopy(
        lineage
    )
    values["data"]["reservation_retry"]["lineage"] = copy.deepcopy(lineage)
    for name in ("data_readiness", "data_construction", "exclusions"):
        values[name]["reservation_retry"] = copy.deepcopy(
            values["data"]["reservation_retry"]
        )
    with pytest.raises(capture.CaptureError, match="preparer review"):
        capture._validate_reservation_retry_lineage(
            config=cfg,
            data=values["data"],
            readiness=values["data_readiness"],
            construction=values["data_construction"],
            exclusions=values["exclusions"],
            audit=values["data_audit"],
            acceptance=values["data_audit_acceptance"],
            dependencies=values["dependency_bindings"],
            preparer_review=values["preparer_review"],
        )


def test_validate_only_imports_helpers_from_validated_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, _ = config(tmp_path)
    accepted = json.loads(Path(cfg["base_config"]["path"]).read_text())
    observed: list[object] = []

    class Driver:
        @staticmethod
        def load_helpers(value: object) -> dict[str, object]:
            observed.append(value)
            return {name: object() for name in capture.HELPERS}

    monkeypatch.setattr(capture, "validate_config", lambda _config: {"base_driver": Driver(), "base_config": accepted})
    monkeypatch.setattr(capture, "load_inputs", lambda _config: {"ordered_ids": list(range(1984))})
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    monkeypatch.setattr(capture, "check", lambda _binding: manifest)
    result = capture.validate_only(cfg, "a" * 64)
    assert observed == [accepted]
    assert result["cases_verified"] == 1984
    assert result["cuda_initialized"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("cuda", "minimum_free_bytes"), 49 << 30, "CUDA resource"),
        (("cuda", "external_owner_baseline"), [{"pid": 1}], "CUDA resource"),
        (("capture", "new_cases"), 1983, "new_cases"),
        (("model", "execution_dtype"), "float16", "source model"),
        (("tensor_budget", "source_files"), 1983, "tensor budget"),
    ],
)
def test_config_rejects_scope_resource_and_budget_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: tuple[str, str], value: object, message: str) -> None:
    cfg, _ = config(tmp_path)
    cfg[path[0]][path[1]] = value
    monkeypatch.setattr(capture, "check", lambda value: Path(str(value["path"])))
    monkeypatch.setattr(capture, "validated_base", lambda _config: (object(), {}))
    with pytest.raises(capture.CaptureError, match=message):
        capture.validate_config(cfg)


class FakeTensor:
    def __init__(self, shape: list[int], dtype: str = "torch.float32", requires_grad: bool = False) -> None:
        self.shape = shape
        self.dtype = dtype
        self.requires_grad = requires_grad


def test_qwen_capture_requires_detached_fp32_36_by_2048_geometry() -> None:
    capture.validate_captured_source(FakeTensor([36, 7, 2048]), 7)
    for bad in (FakeTensor([36, 7, 2048], "torch.float16"), FakeTensor([32, 7, 2048]), FakeTensor([36, 7, 8192]), FakeTensor([36, 7, 2048], requires_grad=True)):
        with pytest.raises(capture.CaptureError):
            capture.validate_captured_source(bad, 7)


def test_actual_accepted_transfer_helper_emits_fp32_qwen_content(monkeypatch: pytest.MonkeyPatch) -> None:
    helper_path = STUDY.parent / "qwen-granite-generalization-v1/upload-v1/transfer_runtime.py"
    if str(helper_path.parent) not in sys.path:
        sys.path.insert(0, str(helper_path.parent))
    helper = load(helper_path, "qwen_capture_transfer_boundary_1920")
    runtime = SimpleNamespace(torch=torch, geometry=SimpleNamespace(layers=36, kv_heads=8, head_dim=128), model=object())
    rendered = {"prefix_ids": [1, 2, 3]}
    monkeypatch.setattr(helper, "prefix_cache", lambda *_args: object())
    monkeypatch.setattr(helper.mesh_architectures, "cache_to_content", lambda *_args: torch.zeros((36, 3, 2048), dtype=torch.float32))
    observed = helper.capture_source(runtime, rendered)
    capture.validate_captured_source(observed, 3)


def test_render_validates_all_ids_but_capture_boundary_uses_prefix_only() -> None:
    prefix, continuation, target = [1, 2], [3], [4]
    row = {
        "id": "case",
        "render_checks": {"qwen3": {
            "prefix_ids": {"count": 2, "sha256": capture.canonical(prefix)},
            "continuation_ids": {"count": 1, "sha256": capture.canonical(continuation)},
            "target_ids": {"count": 1, "sha256": capture.canonical(target)},
            "prefix_tokens": 2,
        }},
    }
    rendering = SimpleNamespace(render_natural=lambda *_args, **_kwargs: {"prefix_ids": prefix, "continuation_ids": continuation, "target_ids": target, "prefix_tokens": 2, "geometry": {"pieces": []}, "prefix_sha256": capture.canonical(prefix)})
    rendered = capture.render_case(SimpleNamespace(tokenizer=object()), row, rendering)
    assert rendered["prefix_ids"] == prefix
