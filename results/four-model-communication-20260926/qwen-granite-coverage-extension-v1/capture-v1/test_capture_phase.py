from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
AUDIT = STUDY / "data-audit-v1"
DATA = STUDY / "data-v1"
SPEC = importlib.util.spec_from_file_location("qwen_coverage_capture", HERE / "capture_phase.py")
assert SPEC is not None and SPEC.loader is not None
capture = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = capture
SPEC.loader.exec_module(capture)


def file_binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": capture.sha256(path),
    }


def config() -> dict[str, Any]:
    prior = STUDY.parent / "qwen-granite-generalization-v1"
    code = {
        "driver": file_binding(HERE / "capture_phase.py"),
        "launcher": file_binding(HERE / "test_capture_phase.py"),
        "collector": file_binding(HERE / "test_capture_phase.py"),
    }
    return {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100222,
        "base_driver": file_binding(prior / "eval_phase.py"),
        "base_config": file_binding(prior / "protocol-gh200-v1.json"),
        "data": file_binding(DATA / "cases-v1.json"),
        "data_readiness": file_binding(DATA / "data-readiness-v1.json"),
        "data_construction": file_binding(DATA / "data-construction-v1.json"),
        "exclusions": file_binding(DATA / "exclusions-v1.json"),
        "data_audit": file_binding(AUDIT / "candidate-selection-audit-v1.json"),
        "exposure_closure": file_binding(AUDIT / "exposure-closure-v1.json"),
        "dependency_bindings": file_binding(AUDIT / "dependency-bindings-v1.json"),
        "exclusion_registry": file_binding(AUDIT / "exclusion-registry-v1.json"),
        "plan": file_binding(STUDY / "PLAN.md"),
        "plan_approval": file_binding(STUDY / "prospective-plan-review-v1.json"),
        "code": code,
        "cuda": copy.deepcopy(capture.CUDA),
        "lock": copy.deepcopy(capture.LOCK),
        "output_root": capture.OUTPUT_ROOT,
        "timeout_seconds": capture.TIMEOUT,
        "inner_timeout_seconds": capture.INNER_TIMEOUT,
        "model": copy.deepcopy(capture.MODEL),
        "capture": copy.deepcopy(capture.CAPTURE),
        "tensor_budget": copy.deepcopy(capture.TENSOR_BUDGET),
        "flags": copy.deepcopy(capture.FLAGS),
    }


def test_frozen_data_has_exact_all_new_qwen_capture_arithmetic() -> None:
    cfg = config()
    data = json.loads(Path(cfg["data"]["path"]).read_text())
    by_id, ordered = capture._rows(data, cfg)
    assert len(by_id) == len(ordered) == 576
    assert ordered[:512] == [row["case_id"] for row in data["training_order"]]
    assert ordered[512:] == data["validation_ids"]
    assert sum(
        by_id[case_id]["render_checks"]["qwen3"]["prefix_tokens"]
        for case_id in ordered
    ) == 234_058
    assert cfg["capture"]["total_raw_bytes"] == 234_058 * 36 * 2048 * 4


def test_load_inputs_replays_actual_frozen_lineage() -> None:
    values = capture.load_inputs(config())
    assert len(values["ordered_ids"]) == 576
    assert values["data_readiness"]["verdict"] == (
        "PASS_FROZEN_QWEN_GRANITE_COVERAGE_EXTENSION_DATA"
    )
    assert values["plan_approval"]["gpu_execution_approved"] is False
    changed = config()
    approval = json.loads(Path(changed["plan_approval"]["path"]).read_text())
    approval["inputs"]["audit"]["sha256"] = "0" * 64
    bad = HERE / ".test-bad-approval.json"
    try:
        bad.write_text(json.dumps(approval))
        changed["plan_approval"] = file_binding(bad)
        with pytest.raises(capture.CaptureError, match="plan approval"):
            capture.load_inputs(changed)
    finally:
        bad.unlink(missing_ok=True)


def test_validated_base_uses_underlying_config_not_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config()
    accepted = json.loads(Path(cfg["base_config"]["path"]).read_text())
    assert "helpers" not in cfg
    assert set(accepted["helpers"]) == capture.HELPERS
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(accepted))
    driver_path = tmp_path / "driver.py"
    driver_path.write_text("# bound driver\n")
    cfg["base_config"] = file_binding(base_path)
    cfg["base_driver"] = file_binding(driver_path)
    class Driver:
        pass

    monkeypatch.setattr(capture, "load_module", lambda *_: Driver())
    monkeypatch.setattr(capture, "check", lambda value: Path(str(value["path"])))
    driver, value = capture.validated_base(cfg)
    assert isinstance(driver, Driver)
    assert value is not cfg and value == accepted
    assert "helpers" not in cfg and set(value["helpers"]) == capture.HELPERS


def test_validate_only_imports_helpers_from_validated_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config()
    accepted = json.loads(Path(cfg["base_config"]["path"]).read_text())
    observed: list[object] = []

    class Driver:
        @staticmethod
        def load_helpers(value: object) -> dict[str, object]:
            observed.append(value)
            assert value is accepted
            return {name: object() for name in capture.HELPERS}

    monkeypatch.setattr(
        capture,
        "validate_config",
        lambda _config: {"base_driver": Driver(), "base_config": accepted},
    )
    monkeypatch.setattr(capture, "load_inputs", lambda _config: {"ordered_ids": list(range(576))})
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    monkeypatch.setattr(capture, "check", lambda _binding: manifest)
    result = capture.validate_only(cfg, "a" * 64)
    assert observed == [accepted]
    assert result["imported_helpers"] == sorted(capture.HELPERS)
    assert result["cases_verified"] == 576
    assert result["reused_source_files_verified"] == 0
    assert result["cuda_initialized"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("cuda", "minimum_free_bytes"), 49 << 30, "CUDA resource"),
        (("cuda", "external_owner_baseline"), [{"pid": 1}], "CUDA resource"),
        (("capture", "new_cases"), 575, "new_cases"),
        (("model", "execution_dtype"), "float16", "source model"),
        (("tensor_budget", "source_files"), 575, "tensor budget"),
    ],
)
def test_config_rejects_scope_resource_and_budget_drift(
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str, str],
    value: object,
    message: str,
) -> None:
    cfg = config()
    cfg[path[0]][path[1]] = value
    monkeypatch.setattr(capture, "check", lambda value: Path(str(value["path"])))
    monkeypatch.setattr(
        capture,
        "validated_base",
        lambda _config: (object(), json.loads(Path(config()["base_config"]["path"]).read_text())),
    )
    with pytest.raises(capture.CaptureError, match=message):
        capture.validate_config(cfg)


class FakeTensor:
    def __init__(
        self, shape: list[int], dtype: str = "torch.float32", requires_grad: bool = False
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.requires_grad = requires_grad


def test_qwen_capture_requires_detached_fp32_36_by_2048_geometry() -> None:
    capture.validate_captured_source(FakeTensor([36, 7, 2048]), 7)
    for bad in (
        FakeTensor([36, 7, 2048], "torch.float16"),
        FakeTensor([32, 7, 2048]),
        FakeTensor([36, 7, 8192]),
        FakeTensor([36, 7, 2048], requires_grad=True),
    ):
        with pytest.raises(capture.CaptureError):
            capture.validate_captured_source(bad, 7)


def test_actual_accepted_transfer_helper_emits_fp32_qwen_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper_path = (
        STUDY.parent
        / "qwen-granite-generalization-v1/upload-v1/transfer_runtime.py"
    )
    helper_dir = str(helper_path.parent)
    if helper_dir not in sys.path:
        sys.path.insert(0, helper_dir)
    spec = importlib.util.spec_from_file_location("qwen_capture_transfer_boundary", helper_path)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    runtime = SimpleNamespace(
        torch=torch,
        geometry=SimpleNamespace(layers=36, kv_heads=8, head_dim=128),
        model=object(),
    )
    rendered = {"prefix_ids": [1, 2, 3]}
    monkeypatch.setattr(helper, "prefix_cache", lambda *_args: object())
    monkeypatch.setattr(
        helper.mesh_architectures,
        "cache_to_content",
        lambda *_args: torch.zeros((36, 3, 2048), dtype=torch.float32),
    )
    observed = helper.capture_source(runtime, rendered)
    capture.validate_captured_source(observed, 3)
    monkeypatch.setattr(
        helper.mesh_architectures,
        "cache_to_content",
        lambda *_args: torch.zeros((36, 3, 2048), dtype=torch.float16),
    )
    with pytest.raises(helper.TransferRuntimeError, match="geometry changed"):
        helper.capture_source(runtime, rendered)


def test_render_validates_qwen_ids_but_forwards_prefix_only() -> None:
    row = json.loads((DATA / "cases-v1.json").read_text())["validation_cases"][0]
    check = row["render_checks"]["qwen3"]
    prefix = list(range(check["prefix_ids"]["count"]))
    continuation = list(range(check["continuation_ids"]["count"]))
    target = list(range(check["target_ids"]["count"]))
    row = copy.deepcopy(row)
    for key, ids in (("prefix_ids", prefix), ("continuation_ids", continuation), ("target_ids", target)):
        row["render_checks"]["qwen3"][key]["sha256"] = capture.canonical(ids)
    rendering = SimpleNamespace(
        render_natural=lambda *_args, **_kwargs: {
            "prefix_ids": prefix,
            "continuation_ids": continuation,
            "target_ids": target,
            "prefix_tokens": len(prefix),
            "geometry": {"pieces": []},
            "prefix_sha256": capture.canonical(prefix),
        }
    )
    row["render_checks"]["qwen3"]["prefix_tokens"] = len(prefix)
    rendered = capture.render_case(SimpleNamespace(tokenizer=object()), row, rendering)
    assert {"prefix_ids": rendered["prefix_ids"]} == {"prefix_ids": prefix}
