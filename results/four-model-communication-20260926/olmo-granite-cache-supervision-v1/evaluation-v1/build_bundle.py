"""Build the metadata-only cache-supervision evaluation payload.

The builder snapshots every transported byte through one descriptor and deliberately
keeps historical results and tensors at their accepted remote locations.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REFERENCE = CAMPAIGN / "olmo-granite-selected-layer-comparison-v1"
REMOTE_ROOT = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-cache-supervision-v1/evaluation-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
REFERENCE_REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1"
)
STUDY_REMOTE = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-cache-supervision-v1"
)
REFERENCE_EVAL = REFERENCE / "evaluation-v1"
REFERENCE_PROTOCOL = REFERENCE_EVAL / "protocol-h100-v1.json"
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
TRANSPORTED = {
    "evaluate_phase.py": ROOT / "evaluate_phase.py",
    "launch_evaluation.py": ROOT / "launch_evaluation.py",
    "collect_evaluation.py": ROOT / "collect_evaluation.py",
    "compare_cache_supervision.py": ROOT / "compare_cache_supervision.py",
    "PLAN.md": STUDY / "PLAN.md",
    "prospective-inputs-v1.json": STUDY / "prospective-inputs-v1.json",
    "prospective-plan-review-v1.json": STUDY / "prospective-plan-review-v1.json",
    "fresh-dev-cases-v1.json": STUDY / "data-v1/fresh-dev-cases-v1.json",
    "fresh-dev-independent-acceptance-v1.json": STUDY
    / "data-v1/fresh-dev-independent-acceptance-v1.json",
    "training-independent-acceptance-v1.json": STUDY
    / "training-v1/training-independent-acceptance-v1.json",
    "training-physical-closure-v1.json": STUDY
    / "training-v1/training-physical-closure-v1.json",
    "capture-independent-acceptance-v1.json": STUDY
    / "capture-v1/capture-independent-acceptance-v1.json",
    "capture-physical-closure-v1.json": STUDY
    / "capture-v1/capture-physical-closure-v1.json",
    "reference-training-acceptance.json": REFERENCE
    / "training-resource-contract-v1/training-independent-acceptance-v1.json",
    "reference-training-physical-closure.json": REFERENCE
    / "training-resource-contract-v1/training-physical-closure-v1.json",
    "reference-evaluation-acceptance.json": REFERENCE_EVAL
    / "evaluation-independent-acceptance-v1.json",
    "reference-evaluation-physical-closure.json": REFERENCE_EVAL
    / "evaluation-physical-closure-v1.json",
    "reference-evaluation-comparison.json": REFERENCE_EVAL / "comparison-v1.json",
    "initialization-acceptance.json": REFERENCE
    / "initialization-trace-retry-v1/initialization-independent-acceptance-v1.json",
    "initialization-physical-closure.json": REFERENCE
    / "initialization-trace-retry-v1/initialization-physical-closure-v1.json",
    "calibration-acceptance.json": REFERENCE
    / "calibration-v1/calibration-independent-acceptance-v1.json",
    "calibration-physical-closure.json": REFERENCE
    / "calibration-v1/calibration-physical-closure-v1.json",
    "evaluation-code-review-v1.json": ROOT / "evaluation-code-review-v1.json",
}


def binding(raw: bytes, destination: PurePosixPath | Path) -> dict[str, Any]:
    return {
        "path": str(destination),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".md"}:
        raise ValueError("regular metadata/code file required")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError(f"regular metadata/code file required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("evidence changed during read")
    finally:
        os.close(descriptor)
    return raw, binding(raw, path.resolve())


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError("nonqualifying flags changed")


def write(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def read(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    def accepted(
        prefix: str,
        acceptance: Path,
        result: Path,
        physical: Path,
        schema: str,
        verdict: str,
    ) -> None:
        approval, outcome, closure = read(acceptance), read(result), read(physical)
        for value in (approval, outcome, closure):
            flags(value)
        if (
            approval.get("schema") != schema + "-independent-acceptance/v1"
            or approval.get("verdict") != verdict
            or approval.get("approved") is not True
            or approval.get("config_sha256") != outcome.get("config_sha256")
            or not same(approval.get("result"), snapshot(result)[1])
            or not same(approval.get("physical_closure"), snapshot(physical)[1])
            or closure.get("schema") != schema + "-physical-closure/v1"
            or closure.get("config", {}).get("sha256") != outcome.get("config_sha256")
            or not same(closure.get("result"), snapshot(result)[1])
            or closure.get("strict_zero_cleanup") is not True
            or closure.get("contains_tensors") is not False
        ):
            raise ValueError(prefix + " is not independently accepted")

    training = STUDY / "training-v1"
    capture = STUDY / "capture-v1"
    ref_training = REFERENCE / "training-resource-contract-v1"
    ref_eval = REFERENCE_EVAL
    initialization = REFERENCE / "initialization-trace-retry-v1"
    calibration = REFERENCE / "calibration-v1"
    accepted(
        "training",
        training / "training-independent-acceptance-v1.json",
        training / "retrieved-training-v1/run-v1/result.json",
        training / "training-physical-closure-v1.json",
        "olmo-granite-cache-supervision-training",
        "ACCEPT_VALID_CACHE_SUPERVISION_TRAINING_PHASE",
    )
    accepted(
        "capture",
        capture / "capture-independent-acceptance-v1.json",
        capture / "retrieved-capture-v1/run-v1/result.json",
        capture / "capture-physical-closure-v1.json",
        "olmo-granite-cache-supervision-source-capture",
        "ACCEPT_VALID_CACHE_SUPERVISION_SOURCE_CAPTURE",
    )
    accepted(
        "reference training",
        ref_training / "training-independent-acceptance-v1.json",
        ref_training / "retrieved-training-resource-contract-v1/run-v1/result.json",
        ref_training / "training-physical-closure-v1.json",
        "olmo-granite-selected-layer-training",
        "ACCEPT_VALID_SELECTED_LAYER_TRAINING_PHASE",
    )
    accepted(
        "reference evaluation",
        ref_eval / "evaluation-independent-acceptance-v1.json",
        ref_eval / "retrieved-evaluation-v1/run-v1/result.json",
        ref_eval / "evaluation-physical-closure-v1.json",
        "olmo-granite-selected-layer-comparison-evaluation",
        "ACCEPT_VALID_SELECTED_LAYER_COMPARISON_EVALUATION",
    )
    accepted(
        "initialization",
        initialization / "initialization-independent-acceptance-v1.json",
        initialization / "retrieved-initialization-v1/run-v1/result.json",
        initialization / "initialization-physical-closure-v1.json",
        "olmo-granite-selected-layer-initialization",
        "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION",
    )
    accepted(
        "calibration",
        calibration / "calibration-independent-acceptance-v1.json",
        calibration / "retrieved-calibration-v1/run-v1/result.json",
        calibration / "calibration-physical-closure-v1.json",
        "olmo-granite-selected-layer-calibration",
        "ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION",
    )

    approval = read(STUDY / "prospective-plan-review-v1.json")
    flags(approval)
    if (
        approval.get("verdict") != "APPROVE_FIXED_CACHE_SUPERVISION_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), snapshot(STUDY / "PLAN.md")[1])
        or not same(
            approval.get("prospective_inputs"),
            snapshot(STUDY / "prospective-inputs-v1.json")[1],
        )
    ):
        raise ValueError("prospective plan approval changed")
    read(STUDY / "data-v1/fresh-dev-cases-v1.json")
    dev_acceptance = read(STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json")
    flags(dev_acceptance)
    if (
        dev_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or dev_acceptance.get("approved") is not True
        or dev_acceptance.get("cases") != 64
        or dev_acceptance.get("final_dev_frozen") is not True
        or not same(
            dev_acceptance.get("candidate"),
            snapshot(STUDY / "data-v1/fresh-dev-cases-v1.json")[1],
        )
    ):
        raise ValueError("fresh DEV acceptance changed")
    review = read(ROOT / "evaluation-code-review-v1.json")
    flags(review)
    reviewed = {
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "compare_cache_supervision.py",
        "build_bundle.py",
        "operate.py",
    }
    if (
        review.get("schema")
        != "olmo-granite-cache-supervision-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_CACHE_SUPERVISION_EVALUATION_CODE"
        or review.get("approved") is not True
        or not reviewed <= set(review.get("files", {}))
    ):
        raise ValueError("exact evaluation code review is absent")
    for name in reviewed:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("code changed after review: " + name)
    metadata_paths = (
        REFERENCE_PROTOCOL,
        training
        / "retrieved-training-v1/run-v1/training/adapter-endpoint-primary-monotone-kl-cache-02048.json",
        training / "retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json",
        training / "retrieved-training-v1/run-v1/model-before.json",
        capture / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
        ref_training
        / "retrieved-training-resource-contract-v1/run-v1/training/adapter-endpoint-primary-monotone-02048.json",
        initialization
        / "retrieved-initialization-v1/run-v1/initialization/adapter-seeded-untrained.json",
        initialization
        / "retrieved-initialization-v1/run-v1/initialization/seeded-control-proof.json",
    )
    for path in metadata_paths:
        read(path)
    return {
        "payloads": {name: snapshot(path)[0] for name, path in TRANSPORTED.items()},
        "values": {path: read(path) for path in snapshots if path.suffix == ".json"},
        "raws": {path: value[0] for path, value in snapshots.items()},
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    files = dict(resolved["payloads"])
    if set(files) != set(TRANSPORTED) or any(
        not isinstance(raw, bytes) for raw in files.values()
    ):
        raise ValueError("exact frozen payload inventory required")
    values: Mapping[Path, dict[str, Any]] = resolved["values"]
    raws: Mapping[Path, bytes] = resolved["raws"]

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    def external(path: Path, remote: PurePosixPath) -> dict[str, Any]:
        return binding(raws[path], remote)

    def remote_run(root: PurePosixPath, relative: str) -> PurePosixPath:
        return root / "attempt-v1/run-v1" / relative

    reference_config = values[REFERENCE_PROTOCOL]
    helpers = dict(reference_config["helpers"])
    training_root = STUDY / "training-v1/retrieved-training-v1/run-v1"
    capture_root = STUDY / "capture-v1/retrieved-capture-v1/run-v1"
    ref_training_root = (
        REFERENCE
        / "training-resource-contract-v1/retrieved-training-resource-contract-v1/run-v1"
    )
    ref_eval_root = REFERENCE_EVAL / "retrieved-evaluation-v1/run-v1"
    init_root = (
        REFERENCE / "initialization-trace-retry-v1/retrieved-initialization-v1/run-v1"
    )
    cal_root = REFERENCE / "calibration-v1/retrieved-calibration-v1/run-v1"
    training_remote = STUDY_REMOTE / "training-v1"
    capture_remote = STUDY_REMOTE / "capture-v1"
    ref_training_remote = REFERENCE_REMOTE / "training-resource-contract-v1"
    ref_eval_remote = REFERENCE_REMOTE / "evaluation-v1"
    init_remote = REFERENCE_REMOTE / "initialization-trace-retry-v1"
    cal_remote = REFERENCE_REMOTE / "calibration-v1"

    def run_binding(
        local_root: Path, remote_root: PurePosixPath, relative: str
    ) -> dict[str, Any]:
        return external(local_root / relative, remote_run(remote_root, relative))

    treatment_meta = run_binding(
        training_root,
        training_remote,
        "training/adapter-endpoint-primary-monotone-kl-cache-02048.json",
    )
    reference_meta = run_binding(
        ref_training_root,
        ref_training_remote,
        "training/adapter-endpoint-primary-monotone-02048.json",
    )
    seeded_meta = run_binding(
        init_root, init_remote, "initialization/adapter-seeded-untrained.json"
    )
    treatment_value = values[
        training_root / "training/adapter-endpoint-primary-monotone-kl-cache-02048.json"
    ]
    reference_value = values[
        ref_training_root / "training/adapter-endpoint-primary-monotone-02048.json"
    ]
    seeded_value = values[init_root / "initialization/adapter-seeded-untrained.json"]
    training_physical = values[STUDY / "training-v1/training-physical-closure-v1.json"]
    reference_physical = values[
        REFERENCE / "training-resource-contract-v1/training-physical-closure-v1.json"
    ]
    initialization_physical = values[
        REFERENCE
        / "initialization-trace-retry-v1/initialization-physical-closure-v1.json"
    ]
    checkpoint_records = []
    for checkpoint, source in (
        (reference_value["checkpoint"], reference_physical.get("endpoint_stat")),
        (treatment_value["checkpoint"], training_physical.get("endpoint_stat")),
    ):
        if (
            not isinstance(source, Mapping)
            or source.get("path") != checkpoint.get("path")
            or source.get("bytes") != checkpoint.get("bytes")
        ):
            raise ValueError("accepted endpoint stat identity changed")
        checkpoint_records.append(dict(source))
    seeded_stat = next(
        (
            row
            for row in initialization_physical.get(
                "new_checkpoint_stat_identities",
                initialization_physical.get("new_checkpoint_identities", []),
            )
            if row.get("path") == seeded_value["checkpoint"]["path"]
        ),
        None,
    )
    if not isinstance(seeded_stat, Mapping) or not {
        "path",
        "bytes",
        "device",
        "inode",
        "mtime_ns",
    } <= set(seeded_stat):
        raise ValueError("accepted seeded checkpoint stat identity absent")
    checkpoint_records.append(
        {
            key: seeded_stat[key]
            for key in ("path", "bytes", "device", "inode", "mtime_ns")
        }
    )
    anchor = {
        "schema": "olmo-granite-cache-supervision-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": staged("training-physical-closure-v1.json")[
            "sha256"
        ],
        "reference_training_physical_closure_sha256": staged(
            "reference-training-physical-closure.json"
        )["sha256"],
        "initialization_physical_closure_sha256": staged(
            "initialization-physical-closure.json"
        )["sha256"],
        "historical_files_hashed": 0,
        "files": checkpoint_records,
        **FLAGS,
    }
    anchor_raw = (
        json.dumps(anchor, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    files["checkpoint-stat-identities-v1.json"] = anchor_raw
    config = {
        "schema": "olmo-granite-cache-supervision-evaluation-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": helpers,
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "capture_acceptance": staged("capture-independent-acceptance-v1.json"),
        "capture_result": run_binding(capture_root, capture_remote, "result.json"),
        "capture_physical_closure": staged("capture-physical-closure-v1.json"),
        "source_manifest": run_binding(
            capture_root, capture_remote, "source/combined-manifest.json"
        ),
        "training_acceptance": staged("training-independent-acceptance-v1.json"),
        "training_result": run_binding(training_root, training_remote, "result.json"),
        "training_physical_closure": staged("training-physical-closure-v1.json"),
        "reference_training_acceptance": staged("reference-training-acceptance.json"),
        "reference_training_result": run_binding(
            ref_training_root, ref_training_remote, "result.json"
        ),
        "reference_training_physical_closure": staged(
            "reference-training-physical-closure.json"
        ),
        "reference_evaluation_acceptance": staged(
            "reference-evaluation-acceptance.json"
        ),
        "reference_evaluation_result": run_binding(
            ref_eval_root, ref_eval_remote, "result.json"
        ),
        "reference_evaluation_physical_closure": staged(
            "reference-evaluation-physical-closure.json"
        ),
        "reference_evaluation_comparison": staged(
            "reference-evaluation-comparison.json"
        ),
        "initialization_acceptance": staged("initialization-acceptance.json"),
        "initialization_result": run_binding(init_root, init_remote, "result.json"),
        "initialization_physical_closure": staged(
            "initialization-physical-closure.json"
        ),
        "calibration_acceptance": staged("calibration-acceptance.json"),
        "calibration_result": run_binding(cal_root, cal_remote, "result.json"),
        "calibration_physical_closure": staged("calibration-physical-closure.json"),
        "pure_kl_primary_monotone_checkpoint": reference_value["checkpoint"],
        "pure_kl_primary_monotone_metadata": reference_meta,
        "kl_cache_primary_monotone_checkpoint": treatment_value["checkpoint"],
        "kl_cache_primary_monotone_metadata": treatment_meta,
        "seeded_untrained_checkpoint": seeded_value["checkpoint"],
        "seeded_untrained_metadata": seeded_meta,
        "seeded_untrained_control_proof": run_binding(
            init_root, init_remote, "initialization/seeded-control-proof.json"
        ),
        "endpoint_frozen": run_binding(
            training_root, training_remote, "training/ENDPOINT-FROZEN.json"
        ),
        "accepted_target_model_manifest": run_binding(
            training_root, training_remote, "model-before.json"
        ),
        "checkpoint_stat_identities": binding(
            anchor_raw, REMOTE / "checkpoint-stat-identities-v1.json"
        ),
        "comparator": staged("compare_cache_supervision.py"),
        "manifest": reference_config["manifest"],
        "plan": staged("PLAN.md"),
        "plan_approval": staged("prospective-plan-review-v1.json"),
        "prospective_inputs": staged("prospective-inputs-v1.json"),
        "code": {
            "driver": staged("evaluate_phase.py"),
            "launcher": staged("launch_evaluation.py"),
            "collector": staged("collect_evaluation.py"),
        },
        "cuda": reference_config["cuda"],
        "lock": reference_config["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "models": reference_config["models"],
        "dimensions": {
            "source_layers": 32,
            "source_width": 8192,
            "target_layers": 40,
            "target_width": 2048,
            "rank": 256,
            "residual_rank": 64,
        },
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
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
    write(ROOT / "protocol-h100-v1.json", config_raw)
    files["protocol-h100-v1.json"] = config_raw
    if len(files) > 40:
        raise ValueError("upload inventory exceeds transport cap")
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        write(stage / name, raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
        **FLAGS,
    }
    manifest_raw = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    write(ROOT / "upload-manifest-v1.json", manifest_raw)
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    with archive_path.open("xb") as raw_stream:
        with gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, raw in sorted(files.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(raw)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(raw))
    archive_raw = archive_path.read_bytes()
    return {
        "config": binding(config_raw, REMOTE / "protocol-h100-v1.json"),
        "manifest": binding(manifest_raw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive_raw, REMOTE_ROOT / archive_path.name),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
