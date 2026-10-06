from __future__ import annotations

import importlib.util
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "coverage_extension_capture", HERE / "capture_phase.py"
)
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


def dump(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return file_binding(path)


def case(index: int, split: str) -> dict[str, Any]:
    case_id = f"case-{index:04d}"
    prefix = [index % 997 + 1, index % 991 + 2]
    continuation = [11, 12, 13]
    target = [12, 13]
    return {
        "id": case_id,
        "study_split": split,
        "article_sha256": f"{index + 1:064x}",
        "render_checks": {
            "olmo2": {
                "prefix_tokens": len(prefix),
                "prefix_ids": {
                    "count": len(prefix),
                    "sha256": capture.canonical(prefix),
                },
                "continuation_ids": {
                    "count": len(continuation),
                    "sha256": capture.canonical(continuation),
                },
                "target_ids": {
                    "count": len(target),
                    "sha256": capture.canonical(target),
                },
            }
        },
    }


def base_config(total_tokens: int) -> dict[str, Any]:
    raw = total_tokens * 32 * 8192 * 4
    dummy = {"path": "/tmp/unbound", "bytes": 1, "sha256": "0" * 64}
    return {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": {name: dict(dummy) for name in capture.HELPERS},
        "data": dict(dummy),
        "data_readiness": dict(dummy),
        "data_construction": dict(dummy),
        "exclusions": dict(dummy),
        "data_audit": dict(dummy),
        "exposure_closure": dict(dummy),
        "manifest": dict(dummy),
        "plan": dict(dummy),
        "plan_approval": dict(dummy),
        "code": {"driver": dict(dummy), "launcher": dict(dummy)},
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "device": "cuda:0",
            "disk_reserve_bytes": 30 << 30,
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "protected_pid": 68068,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 30718008,
        },
        "output_root": capture.OUTPUT_ROOT,
        "timeout_seconds": 7200,
        "inner_timeout_seconds": 7080,
        "model": {
            "alias": "olmo2",
            "identity": capture.SOURCE_IDENTITY,
            "artifact_manifest_sha256": capture.SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 2112,
            "training_cases": 2048,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 2112,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": total_tokens,
            "total_raw_bytes": raw,
            "new_source_tokens": total_tokens,
            "new_raw_bytes": raw,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 2112,
            "new_bytes_maximum": 1 << 40,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(capture.FLAGS),
    }


def data_payload() -> dict[str, Any]:
    training = [case(index, "training") for index in range(2048)]
    validation = [case(index, "candidate_validation") for index in range(2048, 2112)]
    order = [
        {"case_id": row["id"], "step": index + 1} for index, row in enumerate(training)
    ]
    return {
        "schema": capture.DATA_SCHEMA,
        "training_cases": training,
        "validation_cases": validation,
        "training_order": order,
        "training_order_sha256": capture.canonical(order),
    }


def test_config_and_frozen_rows_prove_all_new_capacity() -> None:
    data = data_payload()
    config = base_config(2112 * 2)
    capture.validate_config(config)
    by_id, ordered = capture._rows(data, config)
    assert len(by_id) == len(ordered) == 2112
    assert ordered[:2] == ["case-0000", "case-0001"]
    assert ordered[-1] == "case-2111"
    assert config["capture"]["total_raw_bytes"] == 2112 * 2 * 32 * 8192 * 4


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda cfg: cfg["capture"].update(reused_cases=1, new_cases=2111),
            "reused_cases",
        ),
        (lambda cfg: cfg["cuda"].update(minimum_free_bytes=49 << 30), "CUDA resource"),
        (lambda cfg: cfg["model"].update(execution_dtype="float16"), "source model"),
        (
            lambda cfg: cfg["capture"].update(
                dev_continuation_or_target_forward_allowed=True
            ),
            "dev_continuation",
        ),
    ],
)
def test_config_rejects_scope_and_admission_mutations(
    mutation: Any, message: str
) -> None:
    config = base_config(2112 * 2)
    mutation(config)
    with pytest.raises(capture.CaptureError, match=message):
        capture.validate_config(config)


def test_rows_reject_overlap_and_capacity_drift() -> None:
    data = data_payload()
    config = base_config(2112 * 2)
    data["validation_cases"][0]["article_sha256"] = data["training_cases"][0][
        "article_sha256"
    ]
    with pytest.raises(capture.CaptureError, match="articles are not disjoint"):
        capture._rows(data, config)
    data = data_payload()
    config["capture"]["total_source_tokens"] += 1
    config["capture"]["new_source_tokens"] += 1
    config["capture"]["total_raw_bytes"] += 32 * 8192 * 4
    config["capture"]["new_raw_bytes"] += 32 * 8192 * 4
    with pytest.raises(capture.CaptureError, match="capacity arithmetic"):
        capture._rows(data, config)


def test_load_inputs_crosslinks_audit_exposure_and_approval(tmp_path: Path) -> None:
    data = data_payload()
    config = base_config(2112 * 2)
    construction = {"schema": capture.CONSTRUCTION_SCHEMA}
    exclusions = {"schema": capture.EXCLUSIONS_SCHEMA}
    audit = {
        "schema": capture.AUDIT_SCHEMA,
        "selection_seed": 2026100301,
        "runtime_seed": 2026100222,
        "candidate_training_cases": data["training_cases"],
        "candidate_validation_cases": data["validation_cases"],
        "source_prefix_tokens_total": 2112 * 2,
        "projected_source_capture_raw_bytes": 2112 * 2 * 32 * 8192 * 4,
        **capture.FLAGS,
    }
    exposure = {
        "schema": capture.EXPOSURE_SCHEMA,
        "verdict": "PASS_COMPLETE_HISTORICAL_EXPOSURE_CLOSURE",
        **capture.FLAGS,
    }
    for name, value in (
        ("data", data),
        ("data_construction", construction),
        ("exclusions", exclusions),
        ("data_audit", audit),
        ("exposure_closure", exposure),
    ):
        config[name] = dump(tmp_path / f"{name}.json", value)
    plan = tmp_path / "PLAN.md"
    plan.write_text("prospective\n")
    config["plan"] = file_binding(plan)
    driver = tmp_path / "capture_phase.py"
    driver.write_text("# driver\n")
    launcher = tmp_path / "launch_capture.py"
    launcher.write_text("# launcher\n")
    config["code"] = {
        "driver": file_binding(driver),
        "launcher": file_binding(launcher),
    }
    readiness = {
        "schema": capture.READINESS_SCHEMA,
        "verdict": "PASS_FROZEN_COVERAGE_EXTENSION_DATA",
        "cases_sha256": capture.canonical(data),
        "construction_sha256": capture.canonical(construction),
        "exclusions_sha256": capture.canonical(exclusions),
        "launch_approved": False,
        "data_audit": config["data_audit"],
        "exposure_closure": config["exposure_closure"],
        **capture.FLAGS,
    }
    config["data_readiness"] = dump(tmp_path / "readiness.json", readiness)
    approval = {
        "schema": capture.APPROVAL_SCHEMA,
        "verdict": "APPROVE_FROZEN_SOURCE_CAPTURE",
        "approved": True,
        "plan_sha256": config["plan"]["sha256"],
        "data_sha256": config["data"]["sha256"],
        "readiness_sha256": config["data_readiness"]["sha256"],
        **capture.FLAGS,
    }
    config["plan_approval"] = dump(tmp_path / "approval.json", approval)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    config["manifest"] = file_binding(manifest)
    inputs = capture.load_inputs(config)
    assert inputs["ordered_ids"][2048] == "case-2048"
    bad_readiness = copy.deepcopy(readiness)
    bad_readiness["data_audit"]["sha256"] = "f" * 64
    config["data_readiness"] = dump(tmp_path / "bad-readiness.json", bad_readiness)
    with pytest.raises(capture.CaptureError, match="data_audit binding"):
        capture.load_inputs(config)


class FakeTensor:
    def __init__(
        self,
        *,
        shape: list[int],
        dtype: str = "torch.float32",
        requires_grad: bool = False,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.requires_grad = requires_grad


def test_source_payload_requires_detached_fp32_native_geometry() -> None:
    good = FakeTensor(shape=[32, 3, 8192])
    capture.validate_captured_source(good, 3)
    for bad in (
        FakeTensor(shape=[32, 3, 8192], dtype="torch.float16"),
        FakeTensor(shape=[32, 4, 8192]),
        FakeTensor(shape=[32, 3, 8192], requires_grad=True),
    ):
        with pytest.raises(capture.CaptureError):
            capture.validate_captured_source(bad, 3)


def test_render_case_validates_but_does_not_forward_continuation() -> None:
    row = case(3, "candidate_validation")
    prefix, continuation, target = [4, 5], [11, 12, 13], [12, 13]
    observed_scored: list[int] = []
    rendering = SimpleNamespace(
        render_natural=lambda _tokenizer, _case, scored_tokens: (
            observed_scored.append(scored_tokens)
            or {
                "prefix_ids": prefix,
                "continuation_ids": continuation,
                "target_ids": target,
                "prefix_tokens": len(prefix),
                "geometry": {},
                "prefix_sha256": capture.canonical(prefix),
            }
        )
    )
    rendered = capture.render_case(SimpleNamespace(tokenizer=object()), row, rendering)
    forwarded = {"prefix_ids": rendered["prefix_ids"]}
    assert forwarded == {"prefix_ids": prefix}
    assert observed_scored == [64]
