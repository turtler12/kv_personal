"""Build the reviewed repeat-pass evaluation payload without tensor transport."""

from __future__ import annotations
import gzip
import hashlib
import io
import json
import os
import stat
import tarfile
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
BASE = CAMPAIGN / "qwen-granite-coverage-960-v1/evaluation-v1/protocol-gh200-v1.json"
COVERAGE = CAMPAIGN / "qwen-granite-coverage-960-v1"
TRAIN_FIT = CAMPAIGN / "qwen-granite-1536-train-fit-v1"
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
CODE = {
    "driver": "evaluate_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
}
REVIEWED = (
    "evaluate_phase.py",
    "test_evaluate_phase.py",
    "collect_evaluation.py",
    "test_collect_evaluation.py",
    "compare_repeat_pass.py",
    "test_compare_repeat_pass.py",
    "summarize_accepted_evaluation.py",
    "test_summarize_accepted_evaluation.py",
    "build_evaluation_bundle.py",
    "test_build_evaluation_bundle.py",
    "operate_evaluation.py",
    "test_operate_evaluation.py",
    "launch_evaluation.py",
    "test_launch_evaluation.py",
)
PLAN_SHA256 = "701cb2d744bfe91d447b77858596edc03e960ff06e920971b0eed9698871a1f0"
PROSPECTIVE_SHA256 = "ec9284227dc713d200c4bd518fd0c52f0da91beb5653283e46d1a9bc2dbdcf7e"
DRIVER_SHA256 = "4efb587b36baa6a00243f703597974bd78cc0eba78d4f3a4f3c074d348b94af6"
COLLECTOR_SHA256 = "0671bb1b7bf20cd62e62cf6a93a28b3c1b34346287b9af08a6a0ff1971afb936"
COMPARATOR_SHA256 = "b3c1cd26e2627176034657a7dd9d6c186c749a83b782693031bd91ce8396c5d9"
AMENDMENT = ROOT / "retry-amendment-v1.json"
FAILURE = STUDY / "evaluation-v1/startup-failure-evidence-v1.json"
CLARIFICATION = STUDY / "evaluation-v1/startup-failure-clarification-v1.json"
AMENDMENT_SHA256 = "1650960bba9385a21ca938f6ffaf97932eeee54565c7987708df781ae6c1bba2"
CLARIFICATION_SHA256 = "211ec76108b45755dcb9d0a37a9fdfb09d8ee3474b6cb6869dc36ca2e8665567"
ACCEPTED_EVIDENCE = {
    "cache_supervision_h_fresh_dev_acceptance", "cache_supervision_h_fresh_dev_cases",
    "coverage_960_capture_acceptance", "coverage_960_capture_physical_closure",
    "coverage_960_cases", "coverage_960_comparison", "coverage_960_endpoint_frozen",
    "coverage_960_endpoint_metadata", "coverage_960_evaluation_acceptance",
    "coverage_960_evaluation_physical_closure", "coverage_960_evaluation_result",
    "coverage_960_plan", "coverage_960_prospective_inputs", "coverage_960_source_manifest",
    "coverage_960_training_acceptance", "coverage_960_training_physical_closure",
    "coverage_960_training_result", "selected_layer_h_fresh_dev_acceptance",
    "selected_layer_h_fresh_dev_candidate", "train_fit_acceptance",
    "train_fit_comparison", "train_fit_data_acceptance", "train_fit_physical_closure",
    "train_fit_result", "train_fit_selection", "train_fit_source_manifest",
}


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular file required")
        raw = os.read(fd, before.st_size + 1)
        after = os.fstat(fd)
        current = path.lstat()
        if (
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            != (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
            or len(raw) != after.st_size
        ):
            raise ValueError("file changed during read")
        return raw, binding(raw, path.resolve())
    finally:
        os.close(fd)


def snapshot_file(
    path: Path, snapshots: dict[Path, tuple[bytes, dict[str, Any]]]
) -> tuple[bytes, dict[str, Any]]:
    # Keep the final lexical component intact so O_NOFOLLOW cannot be bypassed.
    path = path if path.is_absolute() else (Path.cwd() / path)
    if path not in snapshots:
        snapshots[path] = read_bound(path)
    return snapshots[path]


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and a.get("bytes") == b.get("bytes")
        and a.get("sha256") == b.get("sha256")
    )


def parse(path: Path) -> dict[str, Any]:
    raw, _ = read_bound(path)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("metadata object required")
    return value


def parse_raw(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("metadata object required")
    return value


def false(value: Mapping[str, Any]) -> None:
    if any(value.get(k) is not v for k, v in FLAGS.items()):
        raise ValueError("flags changed")


def write(path: Path, value: Any) -> bytes:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return raw


def paths() -> dict[str, Path]:
    repeat = STUDY / "training-v1"
    capture = STUDY / "capture-v1"
    return {
        "fresh_dev_cases": STUDY / "data-v1/fresh-dev-cases-v1.json",
        "fresh_dev_acceptance": STUDY
        / "data-v1/fresh-dev-independent-acceptance-v1.json",
        "dev_capture_acceptance": capture / "capture-independent-acceptance-v1.json",
        "dev_capture_result": capture / "retrieved-capture-v1/run-v1/result.json",
        "dev_capture_physical_closure": capture / "capture-physical-closure-v1.json",
        "dev_source_manifest": capture
        / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "repeat_training_acceptance": repeat
        / "training-independent-acceptance-v1.json",
        "repeat_training_result": repeat / "retrieved-training-v1/run-v1/result.json",
        "repeat_training_physical_closure": repeat
        / "training-physical-closure-v1.json",
        "repeat_endpoint_02496_metadata": repeat
        / "retrieved-training-v1/run-v1/training/adapter-endpoint-02496.json",
        "endpoint_frozen": repeat
        / "retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json",
        "coverage_training_acceptance": COVERAGE
        / "training-v1/training-independent-acceptance-v1.json",
        "coverage_training_result": COVERAGE
        / "training-v1/retrieved-training-v1/run-v1/result.json",
        "coverage_training_physical_closure": COVERAGE
        / "training-v1/training-physical-closure-v1.json",
        "accepted_endpoint_01536_metadata": COVERAGE
        / "training-v1/retrieved-training-v1/run-v1/training/adapter-endpoint-01536.json",
        "train_fit_selection": TRAIN_FIT / "data-v1/selection-v1.json",
        "train_fit_data_acceptance": TRAIN_FIT
        / "data-v1/data-independent-acceptance-v1.json",
        "train_fit_acceptance": TRAIN_FIT / "train-fit-independent-acceptance-v1.json",
        "train_fit_result": TRAIN_FIT / "retrieved-train-fit-v1/run-v1/result.json",
        "train_fit_physical_closure": TRAIN_FIT / "train-fit-physical-closure-v1.json",
        "train_fit_source_manifest": TRAIN_FIT
        / "data-v1/operative-source-manifest-v1.json",
        "train_native_references": TRAIN_FIT
        / "retrieved-train-fit-v1/run-v1/native/references.json",
        "plan": STUDY / "PLAN.md",
        "prospective_inputs": STUDY / "prospective-inputs-v1.json",
        "plan_approval": STUDY / "prospective-plan-review-v1.json",
        "comparator": ROOT / "compare_repeat_pass.py",
    }


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        return snapshot_file(path, snapshots)

    def metadata(path: Path) -> dict[str, Any]:
        return parse_raw(snapshot(path)[0])

    review_path = ROOT / "evaluation-code-review-v1.json"
    review = metadata(review_path)
    amendment = metadata(AMENDMENT)
    failure = metadata(FAILURE)
    clarification = metadata(CLARIFICATION)
    amendment_binding = snapshot(AMENDMENT)[1]
    failure_binding = snapshot(FAILURE)[1]
    clarification_binding = snapshot(CLARIFICATION)[1]
    false(review)
    false(amendment)
    false(failure)
    false(clarification)
    if (
        review.get("schema")
        != "qwen-granite-repeat-pass-evaluation-resource-contract-code-review/v1"
        or review.get("verdict")
        != "APPROVE_FROZEN_EVALUATION_RESOURCE_CONTRACT_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
        or not same(review.get("retry_amendment"), amendment_binding)
        or not same(review.get("previous_failure"), failure_binding)
    ):
        raise ValueError("exact code review missing")
    for name in REVIEWED:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("reviewed file changed: " + name)
    pins = {
        "evaluate_phase.py": DRIVER_SHA256,
        "collect_evaluation.py": COLLECTOR_SHA256,
        "compare_repeat_pass.py": COMPARATOR_SHA256,
    }
    for name, expected in pins.items():
        if snapshot(ROOT / name)[1]["sha256"] != expected:
            raise ValueError("final reviewed code pin changed: " + name)

    validate_retry(
        amendment,
        failure,
        clarification,
        amendment_binding,
        failure_binding,
        clarification_binding,
        snapshot,
    )

    base = metadata(BASE)
    evidence = paths()
    values = {k: metadata(p) for k, p in evidence.items() if p.suffix == ".json"}
    bindings = {k: snapshot(p)[1] for k, p in evidence.items()}
    if bindings["plan"]["sha256"] != PLAN_SHA256 or bindings["prospective_inputs"]["sha256"] != PROSPECTIVE_SHA256:
        raise ValueError("frozen prospective design changed")
    prospective = values["prospective_inputs"]
    accepted = prospective.get("accepted_evidence_bindings")
    if not isinstance(accepted, dict) or set(accepted) != ACCEPTED_EVIDENCE:
        raise ValueError("accepted evidence inventory changed")
    accepted_values: dict[str, dict[str, Any]] = {}
    for key, claimed in accepted.items():
        if not isinstance(claimed, Mapping) or set(claimed) != {"path", "bytes", "sha256"}:
            raise ValueError("accepted evidence binding changed: " + key)
        path = Path(str(claimed["path"]))
        if not path.is_absolute():
            path = CAMPAIGN.parent.parent / path
        raw, observed = snapshot(path)
        if not same(claimed, observed):
            raise ValueError("accepted evidence changed: " + key)
        if path.suffix == ".json":
            accepted_values[key] = parse_raw(raw)

    approval = values["plan_approval"]
    if (
        approval.get("schema") != "qwen-granite-repeat-pass-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), bindings["plan"])
        or not same(approval.get("prospective_inputs"), bindings["prospective_inputs"])
    ):
        raise ValueError("prospective plan acceptance changed")
    false(prospective)
    false(approval)
    validate_prerequisites(values, bindings)
    return {
        "base": base,
        "paths": evidence,
        "values": values,
        "bindings": bindings,
        "snapshots": snapshots,
        "accepted_values": accepted_values,
        "retry_amendment": amendment_binding,
        "previous_failure": failure_binding,
        "failure_clarification": clarification_binding,
    }


def validate_retry(
    amendment: Mapping[str, Any],
    failure: Mapping[str, Any],
    clarification: Mapping[str, Any],
    _amendment_binding: Mapping[str, Any],
    failure_binding: Mapping[str, Any],
    clarification_binding: Mapping[str, Any],
    snapshot: Any,
) -> None:
    expected_failed = {
        "returncode": 1,
        "measurements": 0,
        "new_native_tensor_count": 0,
        "tensor_artifact_count": 0,
        "task_pids_absent": [517529, 517530],
        "gpu_owners_after_exit": [],
        "original_lock_released": True,
        "strict_zero_receipt": {
            "path": "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-v1/attempt-v1/run-v1/cleanup-error-state.json",
            "bytes": 73,
            "sha256": "645830e964e745608c2db7efb061196358d562ccdee4c29b4fc630aa0c607e4b",
        },
        "strict_zero_receipt_produced": True,
    }
    if (
        _amendment_binding.get("sha256") != AMENDMENT_SHA256
        or clarification_binding.get("sha256") != CLARIFICATION_SHA256
        or
        amendment.get("schema")
        != "qwen-granite-repeat-pass-evaluation-infrastructure-retry-amendment/v1"
        or amendment.get("failed_output") != expected_failed
        or amendment.get("fixed_scientific_contract", {}).get("measurements") != 256
        or amendment.get("fixed_scientific_contract", {}).get("dev_cases") != 64
        or amendment.get("fixed_scientific_contract", {}).get(
            "training_diagnostic_cases"
        )
        != 64
        or not same(amendment.get("failure_evidence"), failure_binding)
        or not same(amendment.get("failure_clarification"), clarification_binding)
        or amendment.get("original_plan", {}).get("sha256") != PLAN_SHA256
        or amendment.get("original_prospective_inputs", {}).get("sha256")
        != PROSPECTIVE_SHA256
    ):
        raise ValueError("retry amendment changed")
    for key in ("failed_phase_config", "failed_phase_manifest"):
        claimed = amendment.get(key)
        if not isinstance(claimed, Mapping):
            raise ValueError("retry predecessor binding missing: " + key)
        observed = snapshot(Path(str(claimed.get("path"))))[1]
        if not same(claimed, observed):
            raise ValueError("retry predecessor binding changed: " + key)
    if (
        failure.get("schema")
        != "qwen-granite-repeat-pass-evaluation-startup-failure-evidence/v1"
        or failure.get("measurement_rows") != 0
        or failure.get("new_native_tensors") != 0
        or failure.get("historical_tensor_reads_or_hashes") != 0
        or failure.get("tensors") != []
        or failure.get("gpu_owners") != []
        or failure.get("task_pids_absent") != [517529, 517530]
        or failure.get("original_lock_released") is not True
        or failure.get("failure_strict_zero_receipt_present") is not False
        or failure_binding.get("sha256")
        != "27c6595e0bda8a09ee946708fd4f166edbea4bce8763661d7040fa18491a15b1"
    ):
        raise ValueError("preserved startup failure changed")
    if (
        clarification.get("schema")
        != "qwen-granite-repeat-pass-evaluation-startup-failure-clarification/v1"
        or not same(clarification.get("evidence"), failure_binding)
        or clarification.get("cleanup")
        != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        or clarification.get("strict_zero_receipt")
        != amendment.get("failed_output", {}).get("strict_zero_receipt")
        or clarification.get("original_evidence_preserved") is not True
        or clarification.get("gpu_job_or_collection_repeated") is not False
    ):
        raise ValueError("startup failure clarification changed")


def validate_prerequisites(
    values: Mapping[str, Mapping[str, Any]], bindings: Mapping[str, Mapping[str, Any]]
) -> None:
    def accepted(prefix: str, schema_prefix: str, verdict: str, physical_verdict: str) -> None:
        acceptance = values[prefix + "_acceptance"]
        result = values[prefix + "_result"]
        physical = values[prefix + "_physical_closure"]
        if (
            acceptance.get("schema") != schema_prefix + "-independent-acceptance/v1"
            or acceptance.get("verdict") != verdict
            or acceptance.get("approved") is not True
            or acceptance.get("config_sha256") != result.get("config_sha256")
            or not same(acceptance.get("result"), bindings[prefix + "_result"])
            or not same(acceptance.get("physical_closure"), bindings[prefix + "_physical_closure"])
            or physical.get("schema") != schema_prefix + "-physical-closure/v1"
            or physical.get("verdict") != physical_verdict
            or physical.get("config", {}).get("sha256") != result.get("config_sha256")
            or not same(physical.get("result"), bindings[prefix + "_result"])
            or physical.get("strict_zero_cleanup") is not True
            or physical.get("contains_tensors") is not False
        ):
            raise ValueError(prefix + " acceptance lineage changed")
        false(acceptance)
        false(result)
        false(physical)

    fresh = values["fresh_dev_acceptance"]
    cases = values["fresh_dev_cases"]
    if (
        fresh.get("schema") != "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1"
        or fresh.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or fresh.get("approved") is not True
        or fresh.get("cases") != 64
        or fresh.get("final_dev_frozen") is not True
        or not same(fresh.get("candidate"), bindings["fresh_dev_cases"])
        or fresh.get("ordered_case_ids_sha256") != cases.get("case_ids_sha256")
    ):
        raise ValueError("fresh DEV acceptance changed")
    false(fresh)
    false(cases)
    accepted(
        "dev_capture", "qwen-granite-repeat-pass-source-capture",
        "ACCEPT_VALID_REPEAT_PASS_SOURCE_CAPTURE_PHASE",
        "PASS_REPEAT_PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
    )
    accepted(
        "repeat_training", "qwen-granite-repeat-pass-training",
        "ACCEPT_VALID_REPEAT_PASS_TRAINING_PHASE",
        "PASS_REPEAT_PASS_TRAINING_PHYSICAL_CLOSURE",
    )
    accepted(
        "coverage_training", "qwen-granite-coverage-960-training",
        "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
        "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE",
    )
    train_acceptance = values["train_fit_acceptance"]
    train_result = values["train_fit_result"]
    train_physical = values["train_fit_physical_closure"]
    train_data = values["train_fit_data_acceptance"]
    if (
        train_acceptance.get("schema") != "qwen-granite-1536-train-fit-independent-acceptance/v1"
        or train_acceptance.get("verdict") != "ACCEPT_VALID_TRAIN_FIT_DIAGNOSTIC"
        or train_acceptance.get("approved") is not True
        or not same(train_acceptance.get("result"), bindings["train_fit_result"])
        or not same(train_acceptance.get("physical_closure"), bindings["train_fit_physical_closure"])
        or train_physical.get("schema") != "qwen-granite-1536-train-fit-physical-closure/v1"
        or train_physical.get("verdict") != "PASS_TRAIN_FIT_PHYSICAL_CLOSURE"
        or not same(train_physical.get("result"), bindings["train_fit_result"])
        or train_result.get("schema") != "qwen-granite-1536-train-fit-result/v1"
        or train_data.get("schema") != "qwen-granite-1536-train-fit-data-independent-acceptance/v1"
        or train_data.get("verdict") != "ACCEPT_FROZEN_TRAIN_FIT_COHORT"
        or not same(train_data.get("selection"), bindings["train_fit_selection"])
        or not same(train_data.get("operative_source_manifest"), bindings["train_fit_source_manifest"])
    ):
        raise ValueError("TRAIN-fit acceptance lineage changed")
    for value in (train_acceptance, train_result, train_physical, train_data):
        false(value)


def protocol(
    resolved: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, bytes], dict[str, bytes]]:
    base = resolved["base"]
    p = resolved["paths"]
    v = resolved["values"]
    anchors = {
        "schema": "qwen-granite-repeat-pass-evaluation-checkpoint-stat-anchors/v1",
        "historical_files_hashed": 0,
        "files": [
            v["coverage_training_physical_closure"]["endpoint_stat"],
            v["repeat_training_physical_closure"]["endpoint_stat"],
            v["coverage_training_physical_closure"]["seeded_control_stat"],
        ],
    }
    derived = {
        "checkpoint-stat-identities-v1.json": (
            json.dumps(anchors, indent=2, sort_keys=True) + "\n"
        ).encode()
    }

    def remote_name(key: str) -> str:
        if key == "plan":
            return "PLAN.md"
        if key == "comparator":
            return "compare_repeat_pass.py"
        return key + ".json"

    snapshots = resolved["snapshots"]

    def raw(path: Path) -> bytes:
        path = path if path.is_absolute() else (Path.cwd() / path)
        return snapshots[path][0]

    sources = {remote_name(key): raw(path) for key, path in p.items()}
    sources.update({name: raw(ROOT / name) for name in CODE.values()})
    sources["evaluation-code-review-v1.json"] = raw(
        ROOT / "evaluation-code-review-v1.json"
    )
    sources["retry-amendment-v1.json"] = raw(AMENDMENT)
    sources["previous-failure-evidence-v1.json"] = raw(FAILURE)
    sources["previous-failure-clarification-v1.json"] = raw(CLARIFICATION)

    def bind(key: str) -> dict[str, Any]:
        return binding(raw(p[key]), REMOTE / remote_name(key))

    config = {
        "schema": "qwen-granite-repeat-pass-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": base["helpers"],
        **{
            k: bind(k)
            for k in p
            if k not in {"comparator", "repeat_endpoint_02496_metadata"}
        },
        "comparator": binding(
            raw(ROOT / "compare_repeat_pass.py"),
            REMOTE / "compare_repeat_pass.py",
        ),
        "accepted_endpoint_01536_checkpoint": v["accepted_endpoint_01536_metadata"][
            "checkpoint"
        ],
        "accepted_endpoint_01536_metadata": bind("accepted_endpoint_01536_metadata"),
        "repeat_pass_endpoint_02496_checkpoint": v["repeat_endpoint_02496_metadata"][
            "checkpoint"
        ],
        "repeat_pass_endpoint_02496_metadata": bind("repeat_endpoint_02496_metadata"),
        "seeded_untrained_checkpoint": base["seeded_untrained_checkpoint"],
        "seeded_untrained_metadata": base["seeded_untrained_metadata"],
        "endpoint_frozen": bind("endpoint_frozen"),
        "accepted_target_model_manifest": base["accepted_target_model_manifest"],
        "checkpoint_stat_identities": binding(
            derived["checkpoint-stat-identities-v1.json"],
            REMOTE / "checkpoint-stat-identities-v1.json",
        ),
        "code": {
            k: binding(raw(ROOT / name), REMOTE / name)
            for k, name in CODE.items()
        },
        "manifest": base["manifest"],
        "cuda": base["cuda"],
        "lock": base["lock"],
        "models": base["models"],
        "dimensions": base["dimensions"],
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 2400,
        "inner_timeout_seconds": 2280,
        "flags": FLAGS,
    }
    return config, sources, derived


def build() -> dict[str, Any]:
    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    resolved = inputs()
    config, sources, derived = protocol(resolved)
    config_raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    files = dict(sources)
    files.update(derived)
    files["protocol-gh200-v1.json"] = config_raw
    if len(files) != len(set(files)) or any("/" in name for name in files):
        raise ValueError("flat payload inventory changed")
    # All validation and serialization is complete before the first output is created.
    raw = write(ROOT / "protocol-gh200-v1.json", config)
    if raw != config_raw:
        raise ValueError("config serialization changed")
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, data in files.items():
        (stage / name).write_bytes(data)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {n: binding(data, REMOTE / n) for n, data in sorted(files.items())},
    }
    mraw = write(ROOT / "upload-manifest-v1.json", manifest)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return {
        "config": binding(config_raw, REMOTE / "protocol-gh200-v1.json"),
        "manifest": binding(mraw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), REMOTE_ROOT / archive.name),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
