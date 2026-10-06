"""Freeze evaluation only after accepted fixed960 training; metadata transport only."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
TRAIN = STUDY / "training-v1"
BASE = STUDY.parent / "qwen-granite-generalization-v1"
PRIOR = STUDY.parent / "qwen-granite-coverage-extension-v1" / "training-v1"
PRIOR_EVAL = STUDY.parent / "qwen-granite-coverage-extension-v1" / "evaluation-resource-retry-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-960-v1/evaluation-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
TRAIN_SHA = "5ecbe23c3b5033be20d7e6c5319d0feb8d1e3f4a4b3afaa7e5f305c152c8cf95"
BASE_SHA = "b4fdc2dbc898dd73f3b434c4d4c35764ef68ca442cb6d7229008b9bfe7e5418e"
CODE = {
    "driver": "eval_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
}
REVIEWED_FILES = (
    *CODE.values(),
    "operate_evaluation.py",
    "build_evaluation_bundle.py",
    "compare_extension.py",
    "evaluate_extension.py",
)

# Reuse the approved, immutable metadata-only builder primitives.
PRIMITIVES = TRAIN / "build_training_bundle.py"
if (
    hashlib.sha256(PRIMITIVES.read_bytes()).hexdigest()
    != "2e96f38d054b106abb43d70db6c9b1d4786ca1393b55338bbca82a9208da1a37"
):
    raise RuntimeError("accepted metadata builder changed")
SPEC = importlib.util.spec_from_file_location(
    "qwen_extension_metadata_primitives", PRIMITIVES
)
assert SPEC and SPEC.loader
UTIL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(UTIL)
digest, binding, read = UTIL.digest, UTIL.binding, UTIL.read
same, false_flags, write, value_binding = (
    UTIL.same,
    UTIL.false_flags,
    UTIL.write,
    UTIL.value_binding,
)
FLAGS = UTIL.FLAGS


def validate_review() -> None:
    review = read(ROOT / "evaluation-code-review-v1.json")
    if (
        review.get("schema")
        != "qwen-granite-coverage-960-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_FROZEN_EVALUATION_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED_FILES)
    ):
        raise ValueError("exact independent evaluation review absent")
    false_flags(review)
    for name in REVIEWED_FILES:
        if not same(review["files"][name], binding(ROOT / name)):
            raise ValueError("code changed after review: " + name)


def validate_training(
    acceptance: Mapping[str, Any],
    result: Mapping[str, Any],
    physical: Mapping[str, Any],
    result_ref: Mapping[str, Any],
    physical_ref: Mapping[str, Any],
) -> None:
    if (
        acceptance.get("schema")
        != "qwen-granite-coverage-960-training-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != TRAIN_SHA
        or not same(acceptance.get("result"), result_ref)
        or not same(acceptance.get("physical_closure"), physical_ref)
        or result.get("schema") != "qwen-granite-coverage-960-training-result/v1"
        or result.get("config_sha256") != TRAIN_SHA
        or any(
            result.get(k) != v
            for k, v in {
                "updates": 960,
                "prior_updates": 576,
                "added_updates": 960,
                "cumulative_updates": 1536,
                "optimizer_steps": 960,
                "operative_source_cases": 960,
            }.items()
        )
        or result.get("training_performed") is not True
        or result.get("fresh_optimizer") is not True
        or result.get("optimizer_state_resumed") is not False
        or any(
            result.get(k) is not False
            for k in (
                "evaluation_performed",
                "dev_evaluation_performed",
                "dev_source_values_loaded",
            )
        )
        or physical.get("schema")
        != "qwen-granite-coverage-960-training-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE"
        or physical.get("config", {}).get("sha256") != TRAIN_SHA
        or not same(physical.get("result"), result_ref)
        or any(
            physical.get(k) != v
            for k, v in {
                "new_endpoint_files_rehashed": 1,
                "source_files_statted": 960,
                "dev_source_files_statted": 0,
                "source_files_rehashed": 0,
                "historical_checkpoint_files_rehashed": 0,
            }.items()
        )
        or any(
            physical.get(k) is not False
            for k in (
                "starting_checkpoint_rehashed",
                "seeded_control_rehashed",
                "contains_tensors",
            )
        )
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("fixed960 training lacks independently accepted closure")
    for value in (acceptance, result, physical):
        false_flags(value)


def inputs() -> dict[str, Any]:
    validate_review()
    if (
        digest(TRAIN / "protocol-gh200-v1.json") != TRAIN_SHA
        or digest(BASE / "protocol-gh200-v1.json") != BASE_SHA
    ):
        raise ValueError("accepted training/reference config changed")
    train, base, prior = (
        read(TRAIN / "protocol-gh200-v1.json"),
        read(BASE / "protocol-gh200-v1.json"),
        read(PRIOR / "protocol-gh200-v1.json"),
    )
    paths = {
        "training_acceptance": TRAIN / "training-independent-acceptance-v1.json",
        "training_result": TRAIN / "retrieved-training-v1/run-v1/result.json",
        "training_physical_closure": TRAIN / "training-physical-closure-v1.json",
        "extended_endpoint_01536_metadata": TRAIN
        / "retrieved-training-v1/run-v1/training/adapter-endpoint-01536.json",
        "endpoint_frozen": TRAIN
        / "retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json",
    }
    values = {k: read(p) for k, p in paths.items()}
    result, physical = values["training_result"], values["training_physical_closure"]
    validate_training(
        values["training_acceptance"],
        result,
        physical,
        binding(paths["training_result"]),
        binding(paths["training_physical_closure"]),
    )
    endpoint, frozen = values["extended_endpoint_01536_metadata"], values["endpoint_frozen"]
    if (
        not same(result.get("endpoint"), binding(paths["extended_endpoint_01536_metadata"]))
        or not same(result.get("endpoint_frozen"), binding(paths["endpoint_frozen"]))
        or endpoint.get("checkpoint") != physical.get("endpoint")
        or endpoint.get("label") != "endpoint-01536"
        or endpoint.get("step") != 1536
        or frozen.get("endpoint") != result["endpoint"]
        or frozen.get("evaluation_observed") is not False
    ):
        raise ValueError("accepted extended endpoint/freeze changed")
    false_flags(endpoint)
    false_flags(frozen)
    anchors = {
        "schema": "qwen-granite-coverage-960-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": digest(paths["training_physical_closure"]),
        "fit_physical_closure_sha256": prior["fit_physical_closure"]["sha256"],
        "historical_files_hashed": 0,
        "files": [
            physical["starting_checkpoint_stat"],
            physical["endpoint_stat"],
            physical["seeded_control_stat"],
        ],
    }
    expected = (
        train["starting_checkpoint"],
        endpoint["checkpoint"],
        train["seeded_control_checkpoint"],
    )
    for row, checkpoint in zip(anchors["files"], expected, strict=True):
        if (
            set(row) != {"path", "bytes", "device", "inode", "mtime_ns"}
            or row["path"] != checkpoint["path"]
            or row["bytes"] != checkpoint["bytes"]
        ):
            raise ValueError("checkpoint stat anchor changed")
    if not same(train["data"], binding(STUDY / "data-v1/cases-v1.json")) or not same(
        train["plan"], binding(STUDY / "PLAN.md")
    ):
        raise ValueError("frozen prospective inputs changed")
    return {
        "train": train,
        "base": base,
        "paths": paths,
        "values": values,
        "anchors": anchors,
    }


def protocol(
    resolved: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Path], dict[str, Any]]:
    train, values, paths = resolved["train"], resolved["values"], resolved["paths"]
    prior = read(PRIOR / "protocol-gh200-v1.json")
    sources = {
        "training-independent-acceptance-v1.json": paths["training_acceptance"],
        "training-physical-closure-v1.json": paths["training_physical_closure"],
        "evaluation-code-review-v1.json": ROOT / "evaluation-code-review-v1.json",
        "compare_extension.py": ROOT / "compare_extension.py",
        "evaluate_extension.py": ROOT / "evaluate_extension.py",
        "prior-training-acceptance-v1.json": PRIOR / "training-independent-acceptance-v1.json",
        "prior-training-result.json": PRIOR / "retrieved-training-v1/run-v1/result.json",
        "prior-training-physical-closure-v1.json": PRIOR / "training-physical-closure-v1.json",
        "prior-evaluation-acceptance-v1.json": PRIOR_EVAL / "evaluation-independent-acceptance-v1.json",
        "prior-evaluation-result.json": PRIOR_EVAL / "retrieved-evaluation-v1/run-v1/result.json",
        "prior-evaluation-physical-closure-v1.json": PRIOR_EVAL / "evaluation-physical-closure-v1.json",
        "prior-evaluation-comparison-v1.json": PRIOR_EVAL / "comparison-v1.json",
        **{name: ROOT / name for name in CODE.values()},
    }
    derived = {"checkpoint-stat-identities-v1.json": resolved["anchors"]}
    inherited = (
        "data",
        "data_readiness",
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "accepted_target_model_manifest",
        "manifest",
        "plan",
        "plan_approval",
        "cuda",
        "lock",
        "models",
        "dimensions",
    )
    run = Path(train["output_root"]) / "run-v1"
    config = {
        "schema": "qwen-granite-coverage-960-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        **{k: train[k] for k in inherited},
        "helpers": resolved["base"]["helpers"],
        "training_acceptance": binding(
            paths["training_acceptance"],
            REMOTE / "training-independent-acceptance-v1.json",
        ),
        "training_physical_closure": binding(
            paths["training_physical_closure"],
            REMOTE / "training-physical-closure-v1.json",
        ),
        "training_result": binding(paths["training_result"], run / "result.json"),
        "prior_training_acceptance": binding(
            PRIOR / "training-independent-acceptance-v1.json", REMOTE / "prior-training-acceptance-v1.json"
        ),
        "prior_training_result": binding(
            PRIOR / "retrieved-training-v1/run-v1/result.json", REMOTE / "prior-training-result.json"
        ),
        "prior_training_physical_closure": binding(
            PRIOR / "training-physical-closure-v1.json", REMOTE / "prior-training-physical-closure-v1.json"
        ),
        "prior_evaluation_acceptance": binding(
            PRIOR_EVAL / "evaluation-independent-acceptance-v1.json",
            REMOTE / "prior-evaluation-acceptance-v1.json",
        ),
        "prior_evaluation_result": binding(
            PRIOR_EVAL / "retrieved-evaluation-v1/run-v1/result.json",
            REMOTE / "prior-evaluation-result.json",
        ),
        "prior_evaluation_physical_closure": binding(
            PRIOR_EVAL / "evaluation-physical-closure-v1.json",
            REMOTE / "prior-evaluation-physical-closure-v1.json",
        ),
        "prior_evaluation_comparison": binding(
            PRIOR_EVAL / "comparison-v1.json",
            REMOTE / "prior-evaluation-comparison-v1.json",
        ),
        "fit_acceptance": prior["fit_acceptance"],
        "fit_result": prior["fit_result"],
        "fit_physical_closure": prior["fit_physical_closure"],
        "current_endpoint_00576_checkpoint": train["starting_checkpoint"],
        "current_endpoint_00576_metadata": train["starting_checkpoint_metadata"],
        "extended_endpoint_01536_checkpoint": values["extended_endpoint_01536_metadata"][
            "checkpoint"
        ],
        "extended_endpoint_01536_metadata": binding(
            paths["extended_endpoint_01536_metadata"],
            run / "training/adapter-endpoint-01536.json",
        ),
        "endpoint_frozen": binding(
            paths["endpoint_frozen"], run / "training/ENDPOINT-FROZEN.json"
        ),
        "seeded_untrained_checkpoint": train["seeded_control_checkpoint"],
        "seeded_untrained_metadata": train["seeded_control_metadata"],
        "checkpoint_stat_identities": value_binding(
            resolved["anchors"], REMOTE / "checkpoint-stat-identities-v1.json"
        ),
        "comparator": binding(
            ROOT / "compare_extension.py", REMOTE / "compare_extension.py"
        ),
        "postprocessor": binding(
            ROOT / "evaluate_extension.py", REMOTE / "evaluate_extension.py"
        ),
        "code": {
            key: binding(ROOT / name, REMOTE / name) for key, name in CODE.items()
        },
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": FLAGS,
    }
    return config, sources, derived


def build() -> dict[str, Any]:
    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
        "bundle-build-receipt-v1.json",
    ):
        if (ROOT / name).exists():
            raise FileExistsError("immutable build output exists: " + name)
    config, sources, derived = protocol(inputs())
    config_path = ROOT / "protocol-gh200-v1.json"
    names = [*sources, *derived, config_path.name]
    if len(names) != len(set(names)):
        raise ValueError("flat payload collision")
    for path in sources.values():
        digest(path)
    write(config_path, config)
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, path in sources.items():
        shutil.copyfile(path, stage / name)
    for name, value in derived.items():
        write(stage / name, value)
    shutil.copyfile(config_path, stage / config_path.name)
    manifest_path = ROOT / "upload-manifest-v1.json"
    write(
        manifest_path,
        {
            "schema": "selected-layer-upload/v1",
            "remote_directory": str(REMOTE),
            "contains_tensors": False,
            "files": {name: binding(stage / name, REMOTE / name) for name in names},
        },
    )
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed,
    ):
        with tarfile.open(fileobj=compressed, mode="w|") as tar:
            for name in names:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with (stage / name).open("rb") as file:
                    tar.addfile(info, file)
    result = {
        "config": binding(config_path, REMOTE / config_path.name),
        "manifest": binding(manifest_path, REMOTE_ROOT / manifest_path.name),
        "archive": binding(archive, REMOTE_ROOT / archive.name),
    }
    write(ROOT / "bundle-build-receipt-v1.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
