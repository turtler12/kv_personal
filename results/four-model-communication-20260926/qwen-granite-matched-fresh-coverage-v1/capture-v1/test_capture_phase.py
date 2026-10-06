from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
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


capture = load(HERE / "capture_phase.py", "matched_fresh_capture_tested")


def file_binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": capture.sha256(path),
    }


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def local_accepted_check(value: Any) -> Path:
    """Resolve accepted remote code bindings to their byte-identical local copies."""
    path = Path(str(value["path"]))
    if str(path).startswith("/home/ubuntu/model-mesh-20260926/"):
        path = STUDY.parent / "qwen-granite-generalization-v1/upload-v1" / path.name
    assert path.is_file() and not path.is_symlink()
    assert path.stat().st_size == value["bytes"]
    assert capture.sha256(path) == value["sha256"]
    return path


def row(split: str, bucket: str, number: int) -> dict[str, Any]:
    case_id = f"{split}-{bucket}-{number:04d}"
    tokens = 2 + number % 3
    prefix = list(range(tokens))
    continuation = list(range(100, 165))
    target = continuation[1:]
    return {
        "id": case_id,
        "article_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
        "study_split": "candidate_validation" if split == "dev" else "training",
        "split": split,
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": ("q1", "q2", "q3", "q4")[number % 4],
        "render_checks": {
            "qwen3": {
                "prefix_ids": {
                    "count": tokens,
                    "sha256": capture.canonical(prefix),
                },
                "continuation_ids": {
                    "count": 65,
                    "sha256": capture.canonical(continuation),
                },
                "target_ids": {
                    "count": 64,
                    "sha256": capture.canonical(target),
                },
                "prefix_tokens": tokens,
            }
        },
    }


def fixture(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    buckets = ("approximately-256", "approximately-512")
    validation = [
        row("dev", bucket, number) for bucket in buckets for number in range(32)
    ]
    training = [
        row("train", bucket, number) for bucket in buckets for number in range(480)
    ]
    operative = [item["id"] for item in reversed(training)]
    order = [
        {"case_id": case_id, "epoch": 1, "step": index + 1}
        for index, case_id in enumerate(operative)
    ]
    wrong: dict[str, str] = {}
    evidence: list[dict[str, Any]] = []
    for bucket in buckets:
        rows = [item for item in validation if item["prefix_bucket"] == bucket]
        for index, item in enumerate(rows):
            donor = rows[(index + 1) % len(rows)]
            wrong[item["id"]] = donor["id"]
            evidence.append(
                {
                    "case_id": item["id"],
                    "case_article_sha256": item["article_sha256"],
                    "donor_case_id": donor["id"],
                    "donor_article_sha256": donor["article_sha256"],
                    "prefix_bucket": bucket,
                    "method": "cyclic_next_within_bucket",
                }
            )
    token_total = sum(
        item["render_checks"]["qwen3"]["prefix_tokens"]
        for item in [*validation, *training]
    )
    raw = token_total * 36 * 2048 * 4
    study_serialized = 138_471_398_138
    data: dict[str, Any] = {
        "schema": capture.DATA_SCHEMA,
        "selection_seed": 2026100307,
        "runtime_seed": 2026100222,
        "selection_outcome_blind": True,
        "all_cases_new": True,
        "validation_cases": validation,
        "validation_ids": [item["id"] for item in validation],
        "training_cases": training,
        "training_ids": [item["id"] for item in training],
        "operative_training_ids": operative,
        "training_order": order,
        "training_order_sha256": capture.canonical(order),
        "wrong_source_ids": wrong,
        "wrong_source_evidence": evidence,
        "training_quartile_counts": {
            bucket: {
                quartile: sum(
                    item["prefix_bucket"] == bucket
                    and item["granite_prefix_quantile_stratum"] == quartile
                    for item in training
                )
                for quartile in ("q1", "q2", "q3", "q4")
            }
            for bucket in buckets
        },
        "dev_source_value_access_before_training_acceptance": False,
        "data_selected": True,
        "selection_performed": True,
        "selection_reperformed": False,
        "source_prefix_tokens_total": token_total,
        "projected_source_capture_raw_bytes": raw,
        "storage_projection": {
            "source_capture_files": 1024,
            "source_capture_raw_bytes": raw,
            "new_tensor_files": 1089,
            "serialized_tensor_bytes_upper_bound": study_serialized,
            "minimum_free_bytes": study_serialized + (30 << 30),
            "disk_reserve_bytes": 30 << 30,
        },
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **capture.FLAGS,
    }
    data["payload_sha256"] = capture.canonical(data)
    data_path = tmp_path / "cases-v1.json"
    write(data_path, data)
    ordered = [*data["validation_ids"], *operative]
    acceptance = {
        "schema": capture.DATA_ACCEPTANCE_SCHEMA,
        "verdict": capture.DATA_ACCEPTANCE_VERDICT,
        "approved": True,
        "cases": file_binding(data_path),
        "cases_count": 1024,
        "training_cases": 960,
        "validation_cases": 64,
        "ordered_case_ids_sha256": capture.canonical(ordered),
        "final_cohort_frozen": True,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **capture.FLAGS,
    }
    acceptance_path = tmp_path / "data-independent-acceptance-v1.json"
    write(acceptance_path, acceptance)
    prior = STUDY.parent / "qwen-granite-generalization-v1"
    code = {
        "driver": file_binding(HERE / "capture_phase.py"),
        "launcher": file_binding(HERE / "test_capture_phase.py"),
        "collector": file_binding(HERE / "test_capture_phase.py"),
    }
    source_serialized = math.ceil(raw * 1.10) + capture.TOTAL_CASES * (2 << 20)
    config = {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100222,
        "base_driver": file_binding(prior / "eval_phase.py"),
        "base_config": file_binding(prior / "protocol-gh200-v1.json"),
        "data": file_binding(data_path),
        "data_acceptance": file_binding(acceptance_path),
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
            "total_source_tokens": token_total,
            "total_raw_bytes": raw,
            "new_source_tokens": token_total,
            "new_raw_bytes": raw,
        },
        "tensor_budget": {
            "source_files": 1024,
            "source_raw_bytes": raw,
            "source_serialized_bytes_maximum": source_serialized,
            "study_serialized_bytes_maximum": study_serialized,
            "minimum_free_bytes": study_serialized + (30 << 30),
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": copy.deepcopy(capture.FLAGS),
    }
    return config, data


def test_future_frozen_data_contract_is_dev_first_then_train(tmp_path: Path) -> None:
    config, data = fixture(tmp_path)
    by_id, ordered = capture._rows(data, config)
    assert len(by_id) == len(ordered) == 1024
    assert ordered[:64] == data["validation_ids"]
    assert ordered[64:] == data["operative_training_ids"]
    assert (
        len(
            {
                item["article_sha256"]
                for item in data["validation_cases"] + data["training_cases"]
            }
        )
        == 1024
    )
    assert (
        config["capture"]["total_raw_bytes"]
        == config["capture"]["total_source_tokens"] * 36 * 2048 * 4
    )


def test_load_inputs_requires_independent_data_acceptance(tmp_path: Path) -> None:
    config, _ = fixture(tmp_path)
    values = capture.load_inputs(config)
    assert values["data_acceptance"]["approved"] is True
    assert len(values["ordered_ids"]) == 1024
    path = Path(config["data_acceptance"]["path"])
    changed = json.loads(path.read_text())
    changed["final_cohort_frozen"] = False
    write(path, changed)
    config["data_acceptance"] = file_binding(path)
    with pytest.raises(capture.CaptureError, match="acceptance"):
        capture.load_inputs(config)


def test_coherent_order_or_donor_rebinding_is_rejected(tmp_path: Path) -> None:
    config, data = fixture(tmp_path)
    changed = copy.deepcopy(data)
    changed["validation_cases"][0], changed["validation_cases"][1] = (
        changed["validation_cases"][1],
        changed["validation_cases"][0],
    )
    changed["validation_ids"] = [item["id"] for item in changed["validation_cases"]]
    changed["payload_sha256"] = capture.canonical(
        {key: value for key, value in changed.items() if key != "payload_sha256"}
    )
    with pytest.raises(capture.CaptureError, match="donor"):
        capture._rows(changed, config)
    changed = copy.deepcopy(data)
    changed["training_order"][0], changed["training_order"][1] = (
        changed["training_order"][1],
        changed["training_order"][0],
    )
    changed["operative_training_ids"] = [
        item["case_id"] for item in changed["training_order"]
    ]
    changed["training_order_sha256"] = capture.canonical(changed["training_order"])
    with pytest.raises(capture.CaptureError, match="permutation"):
        capture._rows(changed, config)


def test_actual_config_and_base_helper_contract_validate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _ = fixture(tmp_path)
    monkeypatch.setattr(capture, "_input_path", local_accepted_check)
    validated = capture.validate_config(config)
    assert validated["base_config"]["worker_id"] == "gh200"
    assert set(validated["base_config"]["helpers"]) == capture.HELPERS


def test_validate_only_imports_helpers_without_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _ = fixture(tmp_path)
    monkeypatch.setattr(capture, "_input_path", local_accepted_check)
    result = capture.validate_only(config, "a" * 64)
    assert set(result["imported_helpers"]) == capture.HELPERS
    assert result["cases_verified"] == 1024
    assert result["cuda_initialized"] is False


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("cuda", "minimum_free_bytes"), 49 << 30, "CUDA resource"),
        (("cuda", "external_owner_baseline"), [{"pid": 1}], "CUDA resource"),
        (("capture", "new_cases"), 1023, "new_cases"),
        (("model", "execution_dtype"), "float16", "source model"),
        (("tensor_budget", "source_files"), 1023, "tensor budget"),
    ],
)
def test_config_rejects_scope_resource_and_budget_drift(
    tmp_path: Path,
    path: tuple[str, str],
    value: object,
    message: str,
) -> None:
    config, _ = fixture(tmp_path)
    config[path[0]][path[1]] = value
    with pytest.raises(capture.CaptureError, match=message):
        capture.validate_config(config)


class FakeTensor:
    def __init__(
        self,
        shape: list[int],
        dtype: str = "torch.float32",
        requires_grad: bool = False,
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
        STUDY.parent / "qwen-granite-generalization-v1/upload-v1/transfer_runtime.py"
    )
    if str(helper_path.parent) not in sys.path:
        sys.path.insert(0, str(helper_path.parent))
    helper = load(helper_path, "matched_fresh_capture_transfer_boundary")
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


def test_render_validates_suffix_metadata_but_forwards_prefix_only() -> None:
    prefix, continuation, target = [1, 2], [3], [4]
    item = {
        "id": "case",
        "render_checks": {
            "qwen3": {
                "prefix_ids": {"count": 2, "sha256": capture.canonical(prefix)},
                "continuation_ids": {
                    "count": 1,
                    "sha256": capture.canonical(continuation),
                },
                "target_ids": {"count": 1, "sha256": capture.canonical(target)},
                "prefix_tokens": 2,
            }
        },
    }
    rendering = SimpleNamespace(
        render_natural=lambda *_args, **_kwargs: {
            "prefix_ids": prefix,
            "continuation_ids": continuation,
            "target_ids": target,
            "prefix_tokens": 2,
            "geometry": {"pieces": []},
            "prefix_sha256": capture.canonical(prefix),
        }
    )
    rendered = capture.render_case(SimpleNamespace(tokenizer=object()), item, rendering)
    assert rendered["prefix_ids"] == prefix


def test_runtime_never_contains_native_or_target_capture_paths() -> None:
    source = (HERE / "capture_phase.py").read_text()
    assert "capture_native" not in source
    assert '"target_model_loaded": False' in source
    assert '"recipient_forward_performed": False' in source


@pytest.mark.parametrize(
    "name", ["data", "data_acceptance", "base_config", "base_driver"]
)
def test_input_parsing_and_code_execution_use_single_approved_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    config, _ = fixture(tmp_path)
    original_path = Path(config[name]["path"])
    path = tmp_path / ("replace-" + original_path.name)
    path.write_bytes(original_path.read_bytes())
    config[name] = file_binding(path)
    original_read = capture.read_regular
    reads: list[Path] = []

    def replace_after_snapshot(current: Path) -> bytes:
        raw = original_read(current)
        reads.append(current)
        if current == path:
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"x" * len(raw))
            os.replace(replacement, current)
        return raw

    # Resolve historical remote metadata to local copies, without reopening any
    # already approved input when it is subsequently parsed or compiled.
    def local_path(value: Any) -> Path:
        current = Path(value["path"])
        if str(current).startswith("/home/ubuntu/model-mesh-20260926/"):
            current = (
                STUDY.parent / "qwen-granite-generalization-v1/upload-v1" / current.name
            )
        return current

    monkeypatch.setattr(capture, "read_regular", replace_after_snapshot)
    monkeypatch.setattr(capture, "_input_path", local_path)
    validated = capture.validate_config(config)
    inputs = capture.load_inputs(config, validated["snapshots"])
    assert len(inputs["ordered_ids"]) == 1024
    assert validated["base_config"]["worker_id"] == "gh200"
    assert callable(validated["base_driver"].load_helpers)
    assert validated["base_driver"].load_module.__self__ is validated["snapshots"]
    assert reads.count(path) == 1
    assert path.read_bytes() == b"x" * config[name]["bytes"]


def test_verified_helper_compile_uses_cached_bytes_after_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "helper.py"
    path.write_text("VALUE = 1\n")
    bound = file_binding(path)
    snapshots = capture.InputSnapshots()
    snapshots.read(bound)
    replacement = tmp_path / "replacement.py"
    replacement.write_text("VALUE = 2\n")
    os.replace(replacement, path)
    monkeypatch.setattr(
        capture, "read_regular", lambda _path: pytest.fail("reopened helper")
    )
    module = snapshots.module("captured_helper_race", snapshots.path(bound))
    assert module.VALUE == 1


def test_config_parse_uses_the_hash_verified_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"value":1}')
    claimed = capture.sha256(path)
    original_read = capture.read_regular

    def changed(current: Path) -> bytes:
        raw = original_read(current)
        replacement = tmp_path / "replacement.json"
        replacement.write_text('{"value":2}')
        os.replace(replacement, current)
        return raw

    monkeypatch.setattr(capture, "read_regular", changed)
    assert capture.read_config(path, claimed) == {"value": 1}
    assert json.loads(path.read_text()) == {"value": 2}


def test_input_snapshot_rejects_symlink_and_conflicting_binding(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_text('{"value":1}')
    bound = file_binding(path)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        capture.InputSnapshots().read({**bound, "path": str(link)})
    snapshots = capture.InputSnapshots()
    snapshots.read(bound)
    with pytest.raises(capture.CaptureError, match="bound input changed"):
        snapshots.read({**bound, "sha256": "0" * 64})
