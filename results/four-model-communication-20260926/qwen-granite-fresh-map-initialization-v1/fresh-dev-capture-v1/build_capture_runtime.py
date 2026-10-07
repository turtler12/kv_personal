"""Derive the fresh-map DEV64 source-capture runtime without reading tensors."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
BASE = RESULTS / "qwen-granite-direct-map-quality-v1/capture-v1"
BASE_BUILDER = BASE / "build_capture_runtime.py"
BASE_BUILDER_SHA256 = "4af341e6dfc787c38d1600cb3ffa8dadf8165f6cc6bcb1301cc2f9f4ec49ef4e"
BASE_DATA_SHA256 = "27e09c16c59ebe45b5c342fe08df9ee90cbbfc8a40dfde15a815f2bc818e7012"
BASE_ACCEPTANCE_SHA256 = (
    "4c423d39fdd236342c1f2f7a37c7998dbcea55cd313d250d92d22a89df662db0"
)
PROPOSAL_SHA256 = "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759"
PROPOSAL_REVIEW_SHA256 = (
    "80ae41985e98ed4b5fcdafc55354ddabf5fbefc153029c568a66f750936ec01e"
)
DATA_SHA256 = "c66dd295ce08778905c9a1b8a4f02f56137e8402960dbdcab9c44c5316ac6962"
COHORT_ACCEPTANCE_SHA256 = (
    "9e676db5e629060dd5fead36a46070a4a753d9714ddb8bf7ac28904568d98223"
)
TRAINING_ACCEPTANCE_SCHEMA = (
    "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
)
TRAINING_ACCEPTANCE_VERDICT = "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
TRAINING_RESULT_SCHEMA = (
    "qwen-granite-fresh-map-initialization-paired-training-result/v1"
)
TRAINING_PHYSICAL_SCHEMA = (
    "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1"
)
TRAINING_PHYSICAL_VERDICT = (
    "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
)


class BuildError(RuntimeError):
    pass


def read_exact(path: Path, expected_sha256: str) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise BuildError("regular nonsymlink source required")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()
    identity = lambda value: (  # noqa: E731
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
    )
    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
        or hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise BuildError("accepted direct-map capture builder changed")
    return raw


def _digest(value: str, label: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise BuildError("invalid " + label + " digest")
    return value


def _replace(raw: bytes, old: str, new: str, count: int) -> bytes:
    source = old.encode()
    if raw.count(source) != count:
        raise BuildError(f"expected {count} occurrences of {old!r}")
    return raw.replace(source, new.encode())


def _load_base_builder() -> Any:
    raw = read_exact(BASE_BUILDER, BASE_BUILDER_SHA256)
    module = ModuleType("accepted_direct_map_capture_runtime_builder")
    module.__file__ = str(BASE_BUILDER)
    exec(compile(raw, str(BASE_BUILDER), "exec"), module.__dict__)
    return module


def _proposal_gate() -> tuple[str, str, int]:
    old = """        approval.get("schema_version") != 1
        or approval.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or approval.get("gpu_authorized_by_this_receipt") is not False
        or not _same_content(approval.get("proposal"), config["proposal"])"""
    new = """        approval.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or approval.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or approval.get("approved") is not True
        or approval.get("payload_created") is not False
        or approval.get("gpu_launched") is not False
        or approval.get("implementation_required_before_dispatch") is not True
        or approval.get("reviewed_by") != "/root/direct_map_init"
        or not _same_content(approval.get("proposal"), config["proposal"])"""
    return old, new, 1


def _cohort_gate() -> tuple[str, str, int]:
    old = """        fresh.get("schema") != DATA_ACCEPTANCE_SCHEMA
        or fresh.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or fresh.get("approved") is not True
        or fresh.get("validation_case_count") != DEV_CASES
        or fresh.get("validation_article_count") != DEV_CASES
        or fresh.get("source_prefix_tokens_total")
        != config["capture"]["total_source_tokens"]
        or fresh.get("projected_source_capture_raw_bytes")
        != config["capture"]["total_raw_bytes"]
        or fresh.get("source_serialized_bytes_maximum")
        != config["tensor_budget"]["serialized_bytes_maximum"]
        or not _same_content(fresh.get("data"), config["fresh_dev_cases"])"""
    new = """        fresh.get("schema") != DATA_ACCEPTANCE_SCHEMA
        or fresh.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or fresh.get("approved") is not True
        or fresh.get("cases") != DEV_CASES
        or fresh.get("fresh_dev") is not True
        or fresh.get("frozen_before_screen_results") is not True
        or fresh.get("reviewed_by") != "/root/local_probe_review"
        or not _same_content(fresh.get("cohort"), config["fresh_dev_cases"])"""
    return old, new, 1


def _training_gate() -> tuple[str, str, int]:
    old = """        accepted.get("schema") != TRAINING_ACCEPTANCE_SCHEMA
        or accepted.get("verdict") != "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY"
        or accepted.get("approved") is not True
        or result.get("schema") != TRAINING_RESULT_SCHEMA
        or physical.get("schema") != TRAINING_PHYSICAL_SCHEMA
        or physical.get("verdict")
        != "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE"
        or accepted.get("config_sha256") != config["training_config"]["sha256"]
        or result.get("config_sha256") != config["training_config"]["sha256"]
        or physical.get("config_sha256") != config["training_config"]["sha256"]
        or not _same_content(accepted.get("config"), config["training_config"])
        or not _same_content(accepted.get("result"), config["training_result"])
        or not _same_content(
            accepted.get("physical_closure"), config["training_physical_closure"]
        )
        or not _same_content(physical.get("result"), config["training_result"])
        or [
            result.get(key)
            for key in (
                "probes",
                "forward_backward_passes",
                "optimizer_steps",
                "endpoints_written",
                "tensor_values_written",
                "strict_zero_cleanups",
            )
        ]
        != [2, 4, 2, 0, 0, 2]
        or [
            accepted.get(key)
            for key in (
                "probes",
                "forward_backward_passes",
                "optimizer_steps",
                "strict_zero_cleanups",
            )
        ]
        != [2, 4, 2, 2]
        or physical.get("probe_source_files_statted") != 2
        or physical.get("checkpoint_files_statted") != 2
        or physical.get("historical_tensor_files_rehashed") != 0
        or physical.get("tensor_values_loaded") != 0
        or physical.get("contains_tensors") is not False
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("delegated_predecessor_validation_passed") is not True
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or physical.get("strict_zero_cleanup") is not True
        or not isinstance(physical.get("task_pids_absent"), list)
        or len(physical["task_pids_absent"]) != 2
        or any(type(pid) is not int or pid <= 0 for pid in physical["task_pids_absent"])
        or len(set(physical["task_pids_absent"])) != 2"""
    new = f'''        accepted.get("schema") != TRAINING_ACCEPTANCE_SCHEMA
        or accepted.get("verdict") != "{TRAINING_ACCEPTANCE_VERDICT}"
        or accepted.get("approved") is not True
        or accepted.get("reviewed_by") != "/root/local_probe_review"
        or accepted.get("metadata_files") != 39
        or accepted.get("historical_tensor_files_statted") != 992
        or accepted.get("historical_tensor_files_hashed") != 0
        or accepted.get("endpoints_written") != 2
        or accepted.get("total_updates") != 1920
        or accepted.get("strict_zero_cleanup") is not True
        or set(accepted.get("raw_response", {{}})) != {{"path", "bytes", "sha256"}}
        or set(accepted.get("collector", {{}})) != {{"path", "bytes", "sha256"}}
        or result.get("schema") != TRAINING_RESULT_SCHEMA
        or physical.get("schema") != TRAINING_PHYSICAL_SCHEMA
        or physical.get("verdict") != "{TRAINING_PHYSICAL_VERDICT}"
        or result.get("config_sha256") != config["training_config"]["sha256"]
        or not _same_content(accepted.get("config"), config["training_config"])
        or not _same_content(accepted.get("result"), config["training_result"])
        or not _same_content(
            accepted.get("physical_closure"), config["training_physical_closure"]
        )
        or not _same_content(physical.get("config"), config["training_config"])
        or result.get("arms")
        != [
            "fresh_normalized_depth",
            "fresh_evaluated_direct_primary_monotone_2ff7d727",
        ]
        or [
            result.get(key)
            for key in (
                "updates_per_arm",
                "total_updates",
                "endpoints_written",
                "new_endpoint_hashes",
                "historical_tensor_files_hashed",
                "strict_zero_arm_cleanups",
            )
        ]
        != [960, 1920, 2, 2, 0, 2]
        or result.get("strict_zero_initialization_cleanup") is not True
        or result.get("teacher_use_cache") is not False
        or result.get("native_prefix_content_used") is not False
        or result.get("cache_mse_computed") is not False
        or set(result.get("arm_results", {{}}))
        != {{
            "fresh_normalized_depth",
            "fresh_evaluated_direct_primary_monotone_2ff7d727",
        }}
        or any(
            result["arm_results"][arm].get("updates") != 960
            or result["arm_results"][arm].get("optimizer_steps") != 960
            or result["arm_results"][arm].get("strict_zero_cleanup") is not True
            or result["arm_results"][arm]
            .get("endpoint", {{}})
            .get("checkpoint", {{}})
            .get("path", "")
            .endswith(f"/{{arm}}/adapter-endpoint-{{arm}}-00960.pt")
            is not True
            for arm in result["arms"]
        )
        or len(physical.get("endpoint_stat_identities", [])) != 2
        or [
            result["arm_results"][arm]
            .get("endpoint", {{}})
            .get("checkpoint_stat_identity")
            for arm in result["arms"]
        ]
        != physical.get("endpoint_stat_identities")
        or physical.get("new_endpoint_files_statted") != 2
        or physical.get("new_endpoint_files_hashed_by_collector") != 0
        or physical.get("producer_endpoint_hash_receipts") != 2
        or physical.get("historical_tensor_files_statted") != 992
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("tensor_files_transported") != 0
        or physical.get("contains_tensors") is not False'''
    return old, new, 1


def _capture_replacements(digests: dict[str, str]) -> tuple[tuple[str, str, int], ...]:
    return (
        (
            "qwen-granite-direct-map-quality-source",
            "qwen-granite-fresh-map-initialization-source",
            16,
        ),
        (
            "qwen-granite-direct-map-quality-cases/v1",
            "qwen-granite-fresh-map-initialization-cases/v1",
            1,
        ),
        (
            "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1",
            "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1",
            1,
        ),
        (
            "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT",
            "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64",
            1,
        ),
        (
            "/qwen-granite-direct-map-quality-v1/capture-v1",
            "/qwen-granite-fresh-map-initialization-v1/fresh-dev-capture-v1",
            1,
        ),
        (
            "direct_map_quality_fresh_dev_source_capture",
            "fresh_map_initialization_fresh_dev_source_capture",
            1,
        ),
        ("direct-map-quality DEV cohort", "fresh-map-initialization DEV cohort", 1),
        (
            "4da9de447b331cc6326f4a5bc9d9ae9434b41fdc735f781ba018f7f4776b4797",
            PROPOSAL_SHA256,
            1,
        ),
        (
            "9e258a0f7855bdb81d3f04dd5cc1d9a399ec5104237291d6c9f42310ced60a06",
            PROPOSAL_REVIEW_SHA256,
            1,
        ),
        (BASE_DATA_SHA256, DATA_SHA256, 1),
        (BASE_ACCEPTANCE_SHA256, COHORT_ACCEPTANCE_SHA256, 1),
        ("feasibility_acceptance", "training_acceptance", 4),
        ("feasibility_result", "training_result", 6),
        ("feasibility_physical_closure", "training_physical_closure", 5),
        ("feasibility_config", "training_config", 8),
        ("FEASIBILITY_RESULT_SCHEMA", "TRAINING_RESULT_SCHEMA", 2),
        ("FEASIBILITY_PHYSICAL_SCHEMA", "TRAINING_PHYSICAL_SCHEMA", 2),
        ("FEASIBILITY_ACCEPTANCE_SCHEMA", "TRAINING_ACCEPTANCE_SCHEMA", 2),
        (
            "qwen-granite-cache-supervision-feasibility-result/v1",
            TRAINING_RESULT_SCHEMA,
            1,
        ),
        (
            "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1",
            TRAINING_PHYSICAL_SCHEMA,
            1,
        ),
        (
            "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1",
            TRAINING_ACCEPTANCE_SCHEMA,
            1,
        ),
        (
            '    "training_config": "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28",',
            "\n".join(
                f'    "{name}": "{digests[name]}",'
                for name in (
                    "training_config",
                    "training_acceptance",
                    "training_result",
                    "training_physical_closure",
                )
            ),
            1,
        ),
        _proposal_gate(),
        _cohort_gate(),
        _training_gate(),
        (
            """        raise CaptureError(
            "cache-supervision feasibility is not independently accepted"
        )
    for label, record in (
        ("proposal review", approval),
        ("cohort", data),
        ("cohort acceptance", fresh),
        ("feasibility acceptance", accepted),
        ("feasibility result", result),
        ("feasibility physical closure", physical),
    ):
        _false_flags(record, label)""",
            """        raise CaptureError(
            "fresh-map paired training is not independently accepted"
        )
    for label, record in (
        ("cohort", data),
        ("cohort acceptance", fresh),
        ("training acceptance", accepted),
        ("training result", result),
        ("training physical closure", physical),
    ):
        _false_flags(record, label)""",
            1,
        ),
    )


def _launcher_replacements() -> tuple[tuple[str, str, int], ...]:
    return (
        (
            "qwen-granite-direct-map-quality-source",
            "qwen-granite-fresh-map-initialization-source",
            3,
        ),
        (
            "/qwen-granite-direct-map-quality-v1/capture-v1",
            "/qwen-granite-fresh-map-initialization-v1/fresh-dev-capture-v1",
            1,
        ),
        (
            "fixed direct-map-quality fresh-DEV source capture",
            "fixed fresh-map-initialization fresh-DEV source capture",
            1,
        ),
    )


def _derive(raw: bytes, replacements: tuple[tuple[str, str, int], ...]) -> bytes:
    derived = raw
    for old, new, count in replacements:
        derived = _replace(derived, old, new, count)
    compile(derived, "<fresh-map-capture-runtime>", "exec")
    return derived


def build_capture_runtime(
    *,
    training_config_sha256: str,
    training_acceptance_sha256: str,
    training_result_sha256: str,
    training_physical_sha256: str,
) -> dict[str, bytes]:
    digests = {
        "training_config": _digest(training_config_sha256, "training config"),
        "training_acceptance": _digest(
            training_acceptance_sha256, "training acceptance"
        ),
        "training_result": _digest(training_result_sha256, "training result"),
        "training_physical_closure": _digest(
            training_physical_sha256, "training physical closure"
        ),
    }
    base = _load_base_builder().build_capture_runtime(
        data_sha256=BASE_DATA_SHA256,
        acceptance_sha256=BASE_ACCEPTANCE_SHA256,
    )
    if set(base) != {"capture_phase.py", "launch_capture.py"}:
        raise BuildError("accepted direct-map runtime inventory changed")
    return {
        "capture_phase.py": _derive(
            base["capture_phase.py"], _capture_replacements(digests)
        ),
        "launch_capture.py": _derive(
            base["launch_capture.py"], _launcher_replacements()
        ),
    }


def bindings(runtime: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    if set(runtime) != {"capture_phase.py", "launch_capture.py"}:
        raise BuildError("exact derived runtime inventory required")
    return {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(runtime.items())
    }
