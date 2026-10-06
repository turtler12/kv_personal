"""Freeze the reviewed four-probe feasibility payload; never transport tensors."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/feasibility-allocator42-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
PREDECESSOR = (
    CAMPAIGN / "olmo-granite-selected-layer-comparison-v1/training-resource-contract-v1"
)
BIT_DIAGNOSTIC = STUDY / "alpha-zero-bit-preserving-v1"
RECOMPUTE = STUDY / "alpha-zero-recompute-v1"
PRIOR_RECOMPUTE = STUDY / "feasibility-recompute-v1"
BIT_FEASIBILITY = STUDY / "feasibility-bit-preserving-v1"
RECEIPT_CONTRACT = STUDY / "feasibility-receipt-contract-v1"
PINS = {
    "PLAN.md": "658ac801300392103fcc6450eb878397c0bf692919ff73f557957867e8613368",
    "prospective-inputs-v1.json": "04903ac0fecb4d0c79d4310a8768465e662bdf6784c52e596f2e2c1b1162b8c1",
    "feasibility-resource-amendment-v1.json": "9e2d7f0e0cfa836ce85cb71a1942be2e45ca924dc4d19bc841008a5fdca63b13",
    "feasibility-resource-amendment-review-v1.json": "af1894836582177c5cc9a750f85bfcbae4e29e5147e64f3fd6c818184cfe0d38",
    "fresh-dev-independent-acceptance-v1.json": "bd76599870bccc1c7b3573723e71c36850b215200f323f13225090924a790b60",
    "predecessor-config.json": "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d",
    "retry-amendment-v1.json": "71b106822fc8b3df27ba9245f18589ff7f50c26a02fba455d49dcf25f8356abf",
    "previous-failure-evidence-v1.json": "2ba6f508270cad3d90978c9e16c33a8a4b54f5fc07ba9bf824117f5583199c85",
    "BIT-PRESERVATION-AMENDMENT.md": "cc9f00ea1aab9a714ff68928d3232b3cadef5b4c4510ea2771140427b8cd7380",
    "bit-preservation-plan-review-v1.json": "3c3f7b05d74ce86ba923c8d6b79d396c059317714da5d12515db5d64c851dd7f",
    "bit-preservation-diagnostic-result.json": "789970ea37eb4f8d4b9bd73636d41be6f40e01e73d829706b6cd722bf5c7e6dc",
    "bit-preservation-diagnostic-closure.json": "9bdf2e3f30c7e78ba8fe2cbbbf1faa4a8346cbe8b25ed49eee6556829c8b2b20",
    "bit-preservation-diagnostic-acceptance.json": "f95476ce2fa8674753fa144385377c00e62b7699dea6aef92c2c1e6da4fc02bc",
    "MEMORY-AMENDMENT.md": "8246ed6e775a377445657842986265862405037f45e212ed88f019c678b2eff7",
    "memory-plan-review-v1.json": "29443712e3527650aa1810b340c7e0b0787c2aff1385541fcf4592d030a1d180",
    "memory-failure-evidence-v1.json": "005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c",
    "original_exact_zero_gate.py": "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b",
    "exact_zero_gate.py": "7322d6018f5facea94661a66e1637123956d659f9114581e121548d094b7be65",
    "ALLOCATOR-AMENDMENT.md": "e55e3d833266451d52fb68690a2b9f7b454cf6a7ef22889d7bb04198a82d1c8d",
    "allocator-plan-review-v1.json": "7a3a8586ebac906d5bdf8f8b2d3ecd2cde04a9c421ec1e567287b3e5a6a93a2b",
    "allocator-failure-evidence-v1.json": "87ff44f6afc9e1d112999ee0334195d7aa51c6725def921f2d521abc0df1e01e",
    "allocator-raw-failure-response-v1.json": "b40c771bf0d552d6beb631091ccd1de42efffadffc12daddb1e3f78da68e5805",
}
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
PRODUCTION = (
    "feasibility_phase.py",
    "collect_feasibility.py",
    "build_bundle.py",
    "operate.py",
    "launch_feasibility.py",
)
REVIEWED = PRODUCTION + (
    "test_feasibility_phase.py",
    "test_collect_feasibility.py",
    "test_build_bundle.py",
    "test_operate.py",
    "test_launch_feasibility.py",
    "test_exact_zero_gate.py",
    "exact_zero_gate.py",
)


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".md", ".jsonl"}:
        raise ValueError("metadata/code only")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular file required")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)
        current = path.lstat()

        def identity(s: os.stat_result) -> tuple[int, int, int, int]:
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("file changed during snapshot")
        return raw, binding(raw, path.absolute())
    finally:
        os.close(fd)


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and all(a.get(k) == b.get(k) for k in ("bytes", "sha256"))
    )


def check_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(k) is not False for k in FLAGS):
        raise ValueError("nonqualification flags changed")


def validate_retry(
    retry: Mapping[str, Any],
    failure: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    check_flags(retry)
    check_flags(failure)
    fixed = retry.get("fixed_scientific_contract")
    if (
        retry.get("schema")
        != "olmo-granite-two-source-gate-feasibility-receipt-retry-amendment/v1"
        or not same(retry.get("failure_evidence"), bindings["failure"])
        or not same(retry.get("parent_retry_amendment"), bindings["parent_retry"])
        or not same(retry.get("original_startup_failure"), bindings["original_failure"])
        or not same(retry.get("original_plan"), bindings["plan"])
        or not same(retry.get("original_prospective_inputs"), bindings["prospective"])
        or not same(retry.get("resource_amendment"), bindings["resource_amendment"])
        or not same(
            retry.get("resource_amendment_review"),
            bindings["resource_amendment_review"],
        )
        or retry.get("failed_output")
        != {
            "completed_probes": 0,
            "lock_released": True,
            "optimizer_steps_evidenced_by_stages": 1,
            "forward_backward_passes_evidenced_by_stages": 2,
            "protected_pid": 68068,
            "returncode": 1,
            "strict_zero": True,
            "task_pids_absent": [516872, 516873],
            "tensor_files": 0,
            "tensor_files_hashed": 0,
        }
        or fixed
        != {
            "cohort_selection_or_retraining_permitted": False,
            "endpoint_files": 0,
            "forward_backward_passes": 8,
            "full_paired_training_permitted_before_accepted_feasibility": False,
            "gate_definition_or_initializer_change_permitted": False,
            "historical_tensors_stat_only": True,
            "inner_timeout_seconds": 780,
            "manifest_device_normalization_permitted": False,
            "optimizer_and_extreme_cases_unchanged": True,
            "optimizer_steps": 4,
            "probes": 4,
            "resource_cap_change_permitted": False,
            "source_only_and_source_zero_controls_unchanged": True,
            "threshold_change_permitted": False,
            "timeout_seconds": 900,
        }
        or failure.get("schema")
        != "olmo-granite-two-source-gate-receipt-failure-evidence/v1"
        or failure.get("completed_probes") != 0
        or failure.get("optimizer_steps_evidenced_by_stages") != 1
        or failure.get("forward_backward_passes_evidenced_by_stages") != 2
        or failure.get("tensor_files") != 0
        or failure.get("tensor_files_hashed") != 0
        or failure.get("strict_zero") is not True
        or failure.get("lock_released") is not True
        or failure.get("protected_pid") != 68068
        or failure.get("task_pids_absent") != [516872, 516873]
    ):
        raise ValueError("device retry lineage changed")


def validate_bit_preservation(
    amendment: bytes,
    approval: Mapping[str, Any],
    result: Mapping[str, Any],
    closure: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    check_flags(approval)
    check_flags(result)
    check_flags(closure)
    check_flags(acceptance)
    if (
        hashlib.sha256(amendment).hexdigest() != PINS["BIT-PRESERVATION-AMENDMENT.md"]
        or set(approval)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "scope",
            "amendment",
            "diagnostic_result",
            "diagnostic_closure",
            "diagnostic_acceptance",
            "exact_zero_gate",
            *FLAGS,
        }
        or approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-bit-preserving-plan-review/v1"
        or approval.get("verdict")
        != "APPROVE_FIXED_FOUR_PROBE_BIT_PRESERVING_FEASIBILITY"
        or approval.get("approved") is not True
        or approval.get("scope")
        != "Original four isolated feasibility probes only, eight forward/backward passes and four disposable updates; no paired training or qualification."
        or approval.get("amendment") != bindings["amendment"]
        or approval.get("diagnostic_result") != bindings["result"]
        or approval.get("diagnostic_closure") != bindings["closure"]
        or approval.get("diagnostic_acceptance") != bindings["acceptance"]
        or approval.get("exact_zero_gate") != bindings["gate"]
        or acceptance.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-bit-preserving-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_ALPHA_ZERO_BIT_PRESERVING_DIAGNOSTIC"
        or acceptance.get("approved") is not True
        or acceptance.get("strict_identity_gate_passed") is not True
        or acceptance.get("legacy_control_comparisons_exact") != 18
        or acceptance.get("fresh_tensor_comparisons_exact") != 97
        or acceptance.get("forward_backward_passes") != 2
        or acceptance.get("optimizer_steps") != 0
        or acceptance.get("new_tensor_files") != 0
        or acceptance.get("historical_tensor_files_rehashed") != 0
        or not same(acceptance.get("result"), bindings["result"])
        or not same(acceptance.get("physical_closure"), bindings["closure"])
        or type(acceptance.get("alpha_gradient_norm")) is not float
        or acceptance["alpha_gradient_norm"] <= 0.0
        or result.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-result/v1"
        or result.get("forward_backward_passes") != 2
        or result.get("optimizer_steps") != 0
        or closure.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-bit-preserving-physical-closure/v1"
        or closure.get("verdict") != "PASS_ALPHA_ZERO_BIT_PRESERVING_PHYSICAL_CLOSURE"
        or closure.get("contains_tensors") is not False
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("new_tensor_files") != 0
    ):
        raise ValueError("bit-preservation diagnostic lineage changed")


def validate_memory_recompute(
    amendment: bytes,
    approval: Mapping[str, Any],
    failure: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    check_flags(approval)
    check_flags(failure)
    if (
        hashlib.sha256(amendment).hexdigest() != PINS["MEMORY-AMENDMENT.md"]
        or set(approval)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "amendment",
            "failure",
            "original_exact_zero_gate",
            "exact_zero_gate",
            "scope",
            *FLAGS,
        }
        or approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-recompute-plan-review/v1"
        or approval.get("verdict")
        != "APPROVE_FIXED_FOUR_PROBE_RECOMPUTE_FEASIBILITY"
        or approval.get("approved") is not True
        or approval.get("scope")
        != "Original four isolated feasibility probes only, eight forward/backward passes and four disposable updates; no paired training or qualification."
        or any(approval.get(key) != bindings[key] for key in bindings)
        or failure.get("schema")
        != "olmo-granite-two-source-gate-feasibility-bit-preserving-memory-failure-evidence/v1"
        or failure.get("returncode") != 1
        or failure.get("completed_probe_receipts") != 1
        or failure.get("strict_zero_cleanup_receipts") != 2
        or failure.get("failure_occurred_during_unwritten_stage")
        != "probe-2-moments-resident-pass-complete"
        or failure.get("result_present") is not False
        or failure.get("work_complete_present") is not False
        or failure.get("strict_zero") is not True
        or failure.get("original_lock_released") is not True
        or failure.get("task_pids_absent") is not True
        or failure.get("only_protected_gpu_owner_present") is not True
        or failure.get("protected_pid") != 68068
        or failure.get("tensor_files_collected") != 0
        or failure.get("tensor_files_hashed") != 0
        or failure.get("tensor_values_read_by_failure_collector") is not False
        or failure.get("new_tensor_files_expected_by_frozen_phase") != 0
    ):
        raise ValueError("memory recompute lineage changed")


def validate_allocator42(
    amendment: bytes,
    approval: Mapping[str, Any],
    failure_binding: Mapping[str, Any],
    raw_failure_binding: Mapping[str, Any],
    amendment_binding: Mapping[str, Any],
) -> None:
    check_flags(approval)
    if (
        hashlib.sha256(amendment).hexdigest() != PINS["ALLOCATOR-AMENDMENT.md"]
        or set(approval)
        != {
            "schema", "verdict", "approved", "amendment", "failure",
            "raw_failure", "allocator_limit_bytes", "process_ceiling_bytes",
            "scope", *FLAGS,
        }
        or approval.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-plan-review/v1"
        or approval.get("verdict")
        != "APPROVE_FIXED_FOUR_PROBE_ALLOCATOR42_FEASIBILITY"
        or approval.get("approved") is not True
        or approval.get("amendment") != amendment_binding
        or approval.get("failure") != failure_binding
        or approval.get("raw_failure") != raw_failure_binding
        or approval.get("allocator_limit_bytes") != 42 << 30
        or approval.get("process_ceiling_bytes") != 43 << 30
        or approval.get("scope")
        != "Original four isolated feasibility probes only; 42GiB allocator, unchanged 43GiB process ceiling, no paired training or qualification."
    ):
        raise ValueError("allocator42 lineage changed")


def file_sources() -> dict[str, Path]:
    sources = {name: ROOT / name for name in PRODUCTION}
    sources.update(
        {
            name: STUDY / name
            for name in (
                "PLAN.md",
                "prospective-inputs-v1.json",
                "prospective-plan-review-v1.json",
                "feasibility-resource-amendment-v1.json",
                "feasibility-resource-amendment-review-v1.json",
            )
        }
    )
    sources.update(
        {
            name: STUDY / "data-v1" / name
            for name in (
                "fresh-dev-cases-v1.json",
                "fresh-dev-independent-acceptance-v1.json",
            )
        }
    )
    sources["predecessor-config.json"] = PREDECESSOR / "protocol-h100-v1.json"
    sources["retry-amendment-v1.json"] = RECEIPT_CONTRACT / "retry-amendment-v1.json"
    sources["previous-failure-evidence-v1.json"] = (
        STUDY / "feasibility-device-contract-v1/receipt-failure-evidence-v1.json"
    )
    sources["code-review-v1.json"] = ROOT / "code-review-v1.json"
    sources["BIT-PRESERVATION-AMENDMENT.md"] = (
        BIT_FEASIBILITY / "BIT-PRESERVATION-AMENDMENT.md"
    )
    sources["bit-preservation-plan-review-v1.json"] = (
        BIT_FEASIBILITY / "bit-preservation-plan-review-v1.json"
    )
    sources["bit-preservation-diagnostic-result.json"] = (
        BIT_DIAGNOSTIC / "retrieved-diagnostic-v1/run-v1/result.json"
    )
    sources["bit-preservation-diagnostic-closure.json"] = (
        BIT_DIAGNOSTIC / "diagnostic-physical-closure-v1.json"
    )
    sources["bit-preservation-diagnostic-acceptance.json"] = (
        BIT_DIAGNOSTIC / "diagnostic-independent-acceptance-v1.json"
    )
    sources["MEMORY-AMENDMENT.md"] = RECOMPUTE / "MEMORY-AMENDMENT.md"
    sources["memory-plan-review-v1.json"] = PRIOR_RECOMPUTE / "memory-plan-review-v1.json"
    sources["memory-failure-evidence-v1.json"] = (
        BIT_FEASIBILITY / "memory-failure-evidence-v1.json"
    )
    sources["original_exact_zero_gate.py"] = BIT_DIAGNOSTIC / "exact_zero_gate.py"
    sources["exact_zero_gate.py"] = RECOMPUTE / "exact_zero_gate.py"
    sources["ALLOCATOR-AMENDMENT.md"] = ROOT / "ALLOCATOR-AMENDMENT.md"
    sources["allocator-plan-review-v1.json"] = ROOT / "allocator-plan-review-v1.json"
    sources["allocator-failure-evidence-v1.json"] = (
        PRIOR_RECOMPUTE / "memory-failure-evidence-v1.json"
    )
    sources["allocator-raw-failure-response-v1.json"] = (
        PRIOR_RECOMPUTE / "recompute-memory-failure-remote-response-v1.json"
    )
    return sources


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def obj(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    sources = file_sources()
    for name, sha in PINS.items():
        if snapshot(sources[name])[1]["sha256"] != sha:
            raise ValueError("immutable input changed: " + name)
    prospective = obj(STUDY / "prospective-inputs-v1.json")
    for name, bound in prospective["accepted_evidence_bindings"].items():
        if not same(bound, snapshot(Path(bound["path"]))[1]):
            raise ValueError("accepted evidence changed: " + name)
    calibration = prospective["accepted_evidence_bindings"][
        "accepted_calibration_result"
    ]
    sources["calibration-result.json"] = Path(calibration["path"])
    approval = obj(STUDY / "prospective-plan-review-v1.json")
    check_flags(approval)
    if (
        approval.get("approved") is not True
        or approval.get("verdict") != "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN"
    ):
        raise ValueError("plan approval absent")
    if not same(approval.get("plan"), snapshot(STUDY / "PLAN.md")[1]) or not same(
        approval.get("prospective_inputs"),
        snapshot(STUDY / "prospective-inputs-v1.json")[1],
    ):
        raise ValueError("plan approval lineage changed")
    dev_accept = obj(sources["fresh-dev-independent-acceptance-v1.json"])
    check_flags(dev_accept)
    if (
        dev_accept.get("approved") is not True
        or dev_accept.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or dev_accept.get("cases") != 64
        or dev_accept.get("final_dev_frozen") is not True
        or not same(
            dev_accept.get("candidate"), snapshot(sources["fresh-dev-cases-v1.json"])[1]
        )
    ):
        raise ValueError("fresh DEV acceptance changed")
    amendment = obj(sources["feasibility-resource-amendment-v1.json"])
    amendment_review = obj(sources["feasibility-resource-amendment-review-v1.json"])
    check_flags(amendment)
    check_flags(amendment_review)
    if (
        amendment_review.get("approved") is not True
        or amendment_review.get("verdict")
        != "APPROVE_STEADY_STATE_FEASIBILITY_RESOURCE_AMENDMENT"
        or not same(
            amendment_review.get("amendment"),
            snapshot(sources["feasibility-resource-amendment-v1.json"])[1],
        )
    ):
        raise ValueError("resource amendment approval changed")
    retry = obj(sources["retry-amendment-v1.json"])
    failure = obj(sources["previous-failure-evidence-v1.json"])
    validate_retry(
        retry,
        failure,
        {
            "failure": snapshot(sources["previous-failure-evidence-v1.json"])[1],
            "parent_retry": snapshot(Path(retry["parent_retry_amendment"]["path"]))[1],
            "original_failure": snapshot(
                Path(retry["original_startup_failure"]["path"])
            )[1],
            "plan": snapshot(STUDY / "PLAN.md")[1],
            "prospective": snapshot(STUDY / "prospective-inputs-v1.json")[1],
            "resource_amendment": snapshot(
                sources["feasibility-resource-amendment-v1.json"]
            )[1],
            "resource_amendment_review": snapshot(
                sources["feasibility-resource-amendment-review-v1.json"]
            )[1],
        },
    )
    bit_approval = obj(sources["bit-preservation-plan-review-v1.json"])
    bit_result = obj(sources["bit-preservation-diagnostic-result.json"])
    bit_closure = obj(sources["bit-preservation-diagnostic-closure.json"])
    bit_acceptance = obj(sources["bit-preservation-diagnostic-acceptance.json"])
    validate_bit_preservation(
        snapshot(sources["BIT-PRESERVATION-AMENDMENT.md"])[0],
        bit_approval,
        bit_result,
        bit_closure,
        bit_acceptance,
        {
            "amendment": snapshot(sources["BIT-PRESERVATION-AMENDMENT.md"])[1],
            "result": snapshot(sources["bit-preservation-diagnostic-result.json"])[1],
            "closure": snapshot(sources["bit-preservation-diagnostic-closure.json"])[1],
            "acceptance": snapshot(
                sources["bit-preservation-diagnostic-acceptance.json"]
            )[1],
            "gate": snapshot(sources["original_exact_zero_gate.py"])[1],
        },
    )
    memory_approval = obj(sources["memory-plan-review-v1.json"])
    memory_failure = obj(sources["memory-failure-evidence-v1.json"])
    validate_memory_recompute(
        snapshot(sources["MEMORY-AMENDMENT.md"])[0],
        memory_approval,
        memory_failure,
        {
            "amendment": snapshot(sources["MEMORY-AMENDMENT.md"])[1],
            "failure": snapshot(sources["memory-failure-evidence-v1.json"])[1],
            "original_exact_zero_gate": snapshot(
                sources["original_exact_zero_gate.py"]
            )[1],
            "exact_zero_gate": snapshot(sources["exact_zero_gate.py"])[1],
        },
    )
    validate_allocator42(
        snapshot(sources["ALLOCATOR-AMENDMENT.md"])[0],
        obj(sources["allocator-plan-review-v1.json"]),
        snapshot(sources["allocator-failure-evidence-v1.json"])[1],
        snapshot(sources["allocator-raw-failure-response-v1.json"])[1],
        snapshot(sources["ALLOCATOR-AMENDMENT.md"])[1],
    )
    review = obj(ROOT / "code-review-v1.json")
    check_flags(review)
    if (
        set(review)
        != {
            "schema",
            "verdict",
            "approved",
            "files",
            "retry_amendment",
            "previous_failure",
            "bit_preservation_amendment",
            "bit_preservation_approval",
            "bit_preservation_diagnostic_result",
            "bit_preservation_diagnostic_physical_closure",
            "bit_preservation_diagnostic_acceptance",
            "memory_amendment",
            "memory_approval",
            "memory_failure",
            "original_exact_zero_gate",
            "exact_zero_gate",
            "allocator_amendment",
            "allocator_approval",
            "allocator_failure",
            "allocator_raw_failure",
            *FLAGS,
        }
        or review.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_ALLOCATOR42_FEASIBILITY_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
        or not same(
            review.get("retry_amendment"),
            snapshot(sources["retry-amendment-v1.json"])[1],
        )
        or not same(
            review.get("previous_failure"),
            snapshot(sources["previous-failure-evidence-v1.json"])[1],
        )
        or any(
            not same(review.get(key), snapshot(sources[filename])[1])
            for key, filename in (
                ("bit_preservation_amendment", "BIT-PRESERVATION-AMENDMENT.md"),
                ("bit_preservation_approval", "bit-preservation-plan-review-v1.json"),
                (
                    "bit_preservation_diagnostic_result",
                    "bit-preservation-diagnostic-result.json",
                ),
                (
                    "bit_preservation_diagnostic_physical_closure",
                    "bit-preservation-diagnostic-closure.json",
                ),
                (
                    "bit_preservation_diagnostic_acceptance",
                    "bit-preservation-diagnostic-acceptance.json",
                ),
                ("memory_amendment", "MEMORY-AMENDMENT.md"),
                ("memory_approval", "memory-plan-review-v1.json"),
                ("memory_failure", "memory-failure-evidence-v1.json"),
                ("original_exact_zero_gate", "original_exact_zero_gate.py"),
                ("exact_zero_gate", "exact_zero_gate.py"),
                ("allocator_amendment", "ALLOCATOR-AMENDMENT.md"),
                ("allocator_approval", "allocator-plan-review-v1.json"),
                ("allocator_failure", "allocator-failure-evidence-v1.json"),
                (
                    "allocator_raw_failure",
                    "allocator-raw-failure-response-v1.json",
                ),
            )
        )
    ):
        raise ValueError("exact code review absent")
    for name in REVIEWED:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("reviewed code changed: " + name)
    return {
        "predecessor": obj(sources["predecessor-config.json"]),
        "prospective": prospective,
        "amendment": amendment,
        "payloads": {name: snapshot(path)[0] for name, path in sources.items()},
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    config = copy.deepcopy(resolved["predecessor"])
    files = dict(resolved["payloads"])

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    config.update(
        {
            "schema": "olmo-granite-two-source-gate-feasibility-allocator42-config/v1",
            "predecessor_config": staged("predecessor-config.json"),
            "plan": staged("PLAN.md"),
            "plan_approval": staged("prospective-plan-review-v1.json"),
            "prospective_inputs": staged("prospective-inputs-v1.json"),
            "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
            "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
            "feasibility_resource_amendment": staged(
                "feasibility-resource-amendment-v1.json"
            ),
            "feasibility_resource_amendment_review": staged(
                "feasibility-resource-amendment-review-v1.json"
            ),
            "calibration_result": staged("calibration-result.json"),
            "secondary_mapping": resolved["prospective"]["source_maps"]["secondary"],
            "probes": resolved["amendment"]["probe_sequence"],
            "bit_preservation_amendment": staged("BIT-PRESERVATION-AMENDMENT.md"),
            "bit_preservation_approval": staged("bit-preservation-plan-review-v1.json"),
            "bit_preservation_diagnostic_result": staged(
                "bit-preservation-diagnostic-result.json"
            ),
            "bit_preservation_diagnostic_physical_closure": staged(
                "bit-preservation-diagnostic-closure.json"
            ),
            "bit_preservation_diagnostic_acceptance": staged(
                "bit-preservation-diagnostic-acceptance.json"
            ),
            "memory_amendment": staged("MEMORY-AMENDMENT.md"),
            "memory_approval": staged("memory-plan-review-v1.json"),
            "memory_failure": staged("memory-failure-evidence-v1.json"),
            "allocator_amendment": staged("ALLOCATOR-AMENDMENT.md"),
            "allocator_approval": staged("allocator-plan-review-v1.json"),
            "allocator_failure": staged("allocator-failure-evidence-v1.json"),
            "allocator_raw_failure": staged(
                "allocator-raw-failure-response-v1.json"
            ),
            "original_exact_zero_gate": staged("original_exact_zero_gate.py"),
            "code": {
                "driver": staged("feasibility_phase.py"),
                "launcher": staged("launch_feasibility.py"),
                "collector": staged("collect_feasibility.py"),
            },
            "output_root": str(REMOTE_ROOT / "attempt-v1"),
            "timeout_seconds": 900,
            "inner_timeout_seconds": 780,
        }
    )
    config["helpers"] = dict(config["helpers"])
    config["helpers"]["exact_zero_gate"] = staged("exact_zero_gate.py")
    config["cuda"] = dict(config["cuda"])
    config["cuda"]["allocator_limit_bytes"] = 42 << 30
    return config, files


def build() -> dict[str, Any]:
    for name in (
        "protocol-h100-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_raw = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    files["protocol-h100-v1.json"] = config_raw
    if any("/" in name for name in files):
        raise ValueError("flat inventory required")
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        with (stage / name).open("xb") as stream:
            stream.write(raw)
    for name, raw in (
        ("protocol-h100-v1.json", config_raw),
        ("upload-manifest-v1.json", manifest_raw),
    ):
        with (ROOT / name).open("xb") as stream:
            stream.write(raw)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        for name, raw in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(raw), 0o644
            tar.addfile(entry, io.BytesIO(raw))
    return {
        "config": binding(config_raw, ROOT / "protocol-h100-v1.json"),
        "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
