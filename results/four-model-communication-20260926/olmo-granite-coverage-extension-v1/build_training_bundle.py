"""Build the metadata-only coverage-extension training payload.

The builder is closed until the source capture is independently accepted, the
TRAIN-only source view exists, and an independent code review pins every
producer/operator/collector surface. It never reads or transports tensors.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping


STUDY = Path(__file__).resolve().parent
ROOT = STUDY / "training-v1"
CAPTURE = STUDY / "capture-v1"
ROUTE = STUDY.parent / "olmo-granite-route-v1" / "training-admission-retry-v1"
ROUTE_EVALUATION = (
    STUDY.parent / "olmo-granite-route-v1/evaluation-manifest-device-retry-v1"
)
FIT = STUDY.parent / "olmo-granite-adapter-fit-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1/training-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
CAPTURE_CONFIG_SHA256 = "87f65e07f14294dd8fa1b40b63b8dfbd95f192e4bf9e95f86c8a78a8a4ac0e42"
FIT_CONFIG_SHA256 = "6b7f792c2fa902d7f539c67490f8480ae6bfd111e384b91b31a93f6eab260230"
PRIOR_RESULT_SHA256 = "87d8c9451b72dbae2941805688f20fa039dd22b1127646100d29948767797d9b"
PRIOR_PHYSICAL_SHA256 = "27d522d552e7ced806b271e4a57bd76bc9ac40e1015ba376b56e71b5c7c65956"
PRIOR_ACCEPTANCE_SHA256 = "62f4392161d9ffe4d69ede6bbe437abfcb76cd8a4e37834c5a81fe71eccaa8c8"
STARTING_CHECKPOINT_SHA256 = "4c307b4d074703e8c5eff1571e59e10a7fbf35c6b22dd6fa3ae202226eb6683d"
STARTING_METADATA_SHA256 = "a14fcb0d7a355c0303e934ab8a2cbd03d0cb08c491150fa79c7fdd6df8651d46"
TARGET_MANIFEST_SHA256 = "0129e6f9d75761bc2b893310238ce43d06aa8e346608b517a15ade6b7a6ebcb3"
PRIOR_EVALUATION_ACCEPTANCE_SHA256 = "f7d43779d54aeb687619ee9c2cd94326f444323cfdbfe55f5da6c58160550d6c"
PRIOR_EVALUATION_PHYSICAL_SHA256 = "3dfec086a7524ab2609d5d1fc10476cfd391b0a2f2cbba8cd6da5e6ada6f6c7a"
FLAGS = {
    key: False
    for key in (
        "quality_certified", "qualification_allowed", "route_qualified",
        "promotion_allowed", "winner_selected",
    )
}
REVIEWED_FILES = (
    "train_phase.py", "launch_training.py", "operate_training.py",
    "collect_training.py", "build_training_bundle.py",
    "prepare_training_sources.py",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    if local.is_symlink() or not local.is_file():
        raise ValueError(f"not a regular nonsymlink file: {local}")
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest(local)}


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} flags changed")


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def value_binding(value: Any, remote: Path) -> dict[str, Any]:
    raw = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    return {"path": str(remote), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"metadata is not a regular file: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"metadata is not an object: {path}")
    return value


def validate_review(path: Path) -> None:
    review = load_json(path)
    if (
        review.get("schema")
        != "olmo-granite-coverage-extension-training-code-review/v1"
        or review.get("verdict")
        != "APPROVE_COVERAGE_EXTENSION_TRAINING_IMPLEMENTATION"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED_FILES)
    ):
        raise ValueError("exact independent training code review is missing")
    false_flags(review, "training code review")
    for name in REVIEWED_FILES:
        observed = binding(STUDY / name, STUDY / name)
        if not same_content(review["files"][name], observed):
            raise ValueError(f"reviewed training file changed: {name}")


def inputs() -> dict[str, Any]:
    capture_config_path = CAPTURE / "protocol-h100-v1.json"
    if digest(capture_config_path) != CAPTURE_CONFIG_SHA256:
        raise ValueError("accepted capture config changed")
    capture_config = load_json(capture_config_path)
    capture_result_path = CAPTURE / "retrieved-capture-v1/run-v1/result.json"
    capture_physical_path = CAPTURE / "capture-physical-closure-v1.json"
    capture_acceptance_path = CAPTURE / "capture-independent-acceptance-v1.json"
    source_manifest_path = CAPTURE / "retrieved-capture-v1/run-v1/source/combined-manifest.json"
    training_source_path = ROOT / "training-source-manifest-v1.json"
    review_path = ROOT / "training-code-review-v1.json"
    training_approval_path = ROOT / "training-plan-approval-v1.json"
    capture_result = load_json(capture_result_path)
    capture_physical = load_json(capture_physical_path)
    capture_acceptance = load_json(capture_acceptance_path)
    source_manifest = load_json(source_manifest_path)
    training_source = load_json(training_source_path)
    validate_review(review_path)
    training_approval = load_json(training_approval_path)
    if (
        capture_acceptance.get("schema")
        != "olmo-granite-coverage-extension-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or capture_acceptance.get("config_sha256") != CAPTURE_CONFIG_SHA256
        or not same_content(capture_acceptance.get("result"), binding(capture_result_path, capture_result_path))
        or not same_content(
            capture_acceptance.get("physical_closure"),
            binding(capture_physical_path, capture_physical_path),
        )
        or capture_physical.get("schema")
        != "olmo-granite-coverage-extension-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("config", {}).get("sha256") != CAPTURE_CONFIG_SHA256
        or not same_content(capture_physical.get("result"), binding(capture_result_path, capture_result_path))
        or capture_physical.get("new_tensor_files_rehashed") != 2112
        or capture_physical.get("historical_files_rehashed") != 0
        or capture_physical.get("strict_zero_cleanup") is not True
        or capture_result.get("schema")
        != "olmo-granite-coverage-extension-source-capture-result/v1"
        or capture_result.get("config_sha256") != CAPTURE_CONFIG_SHA256
        or not same_content(
            capture_result.get("combined_manifest"), binding(source_manifest_path, source_manifest_path)
        )
    ):
        raise ValueError("capture phase lacks independent accepted physical closure")
    for label, value in (
        ("capture acceptance", capture_acceptance),
        ("capture physical closure", capture_physical),
        ("capture result", capture_result),
        ("source manifest", source_manifest),
        ("TRAIN source manifest", training_source),
    ):
        false_flags(value, label)
    if (
        training_source.get("schema")
        != "olmo-granite-coverage-extension-training-source-manifest/v1"
        or training_source.get("cases") != 2048
        or len(training_source.get("records", [])) != 2048
        or len(training_source.get("dev_case_ids_excluded", [])) != 64
        or len(training_source.get("dev_paths_excluded", [])) != 64
        or not same_content(
            training_source.get("source_manifest"), binding(source_manifest_path, source_manifest_path)
        )
    ):
        raise ValueError("TRAIN-only source manifest is missing or changed")
    if (
        training_approval.get("schema")
        != "olmo-granite-coverage-extension-training-plan-approval/v1"
        or training_approval.get("verdict")
        != "APPROVE_FROZEN_COVERAGE_EXTENSION_TRAINING"
        or training_approval.get("approved") is not True
        or training_approval.get("launch_approved") is not False
        or training_approval.get("plan_sha256") != digest(STUDY / "PLAN.md")
        or training_approval.get("data_sha256") != digest(STUDY / "data-v1/cases-v1.json")
        or training_approval.get("readiness_sha256")
        != digest(STUDY / "data-v1/data-readiness-v1.json")
    ):
        raise ValueError("independent training plan approval is missing")
    false_flags(training_approval, "training plan approval")

    prior_acceptance_path = ROUTE / "training-independent-acceptance-v1.json"
    prior_result_path = ROUTE / "retrieved-training-v1/run-v1/result.json"
    prior_physical_path = ROUTE / "training-physical-closure-v1.json"
    starting_metadata_path = (
        ROUTE / "retrieved-training-v1/run-v1/training/adapter-endpoint-02048.json"
    )
    target_manifest_path = ROUTE / "retrieved-training-v1/run-v1/model-before.json"
    prior_evaluation_acceptance_path = ROUTE_EVALUATION / "evaluation-independent-acceptance-v1.json"
    prior_evaluation_physical_path = ROUTE_EVALUATION / "evaluation-physical-closure-v1.json"
    for path, expected in (
        (prior_acceptance_path, PRIOR_ACCEPTANCE_SHA256),
        (prior_result_path, PRIOR_RESULT_SHA256),
        (prior_physical_path, PRIOR_PHYSICAL_SHA256),
        (starting_metadata_path, STARTING_METADATA_SHA256),
        (target_manifest_path, TARGET_MANIFEST_SHA256),
        (prior_evaluation_acceptance_path, PRIOR_EVALUATION_ACCEPTANCE_SHA256),
        (prior_evaluation_physical_path, PRIOR_EVALUATION_PHYSICAL_SHA256),
    ):
        if digest(path) != expected:
            raise ValueError(f"accepted prior training evidence changed: {path.name}")
    prior_acceptance = load_json(prior_acceptance_path)
    prior_result = load_json(prior_result_path)
    prior_physical = load_json(prior_physical_path)
    starting_metadata = load_json(starting_metadata_path)
    target_manifest = load_json(target_manifest_path)
    prior_evaluation_acceptance = load_json(prior_evaluation_acceptance_path)
    prior_evaluation_physical = load_json(prior_evaluation_physical_path)
    if (
        prior_acceptance.get("schema")
        != "olmo-granite-route-training-independent-acceptance/v1"
        or prior_acceptance.get("verdict") != "ACCEPT_VALID_ROUTE_TRAINING_PHASE"
        or prior_acceptance.get("approved") is not True
        or not same_content(prior_acceptance.get("result"), binding(prior_result_path, prior_result_path))
        or not same_content(
            prior_acceptance.get("physical_closure"),
            binding(prior_physical_path, prior_physical_path),
        )
        or prior_result.get("schema") != "olmo-granite-route-training-result/v1"
        or prior_result.get("updates") != 2048
        or prior_result.get("training_performed") is not True
        or prior_result.get("evaluation_performed") is not False
        or prior_physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
        or prior_physical.get("endpoint", {}).get("sha256") != STARTING_CHECKPOINT_SHA256
        or starting_metadata.get("schema") != "olmo-granite-route-training-checkpoint/v1"
        or starting_metadata.get("label") != "endpoint-02048"
        or starting_metadata.get("step") != 2048
        or starting_metadata.get("checkpoint") != prior_physical.get("endpoint")
        or not same_content(prior_result.get("model_before"), binding(target_manifest_path, target_manifest_path))
        or prior_evaluation_acceptance.get("schema")
        != "olmo-granite-route-evaluation-independent-acceptance/v1"
        or prior_evaluation_acceptance.get("verdict")
        != "ACCEPT_VALID_ROUTE_EVALUATION_PHASE"
        or prior_evaluation_acceptance.get("approved") is not True
        or not same_content(
            prior_evaluation_acceptance.get("physical_closure"),
            binding(prior_evaluation_physical_path, prior_evaluation_physical_path),
        )
        or prior_evaluation_physical.get("schema")
        != "olmo-granite-route-evaluation-physical-closure/v1"
        or prior_evaluation_physical.get("verdict")
        != "PASS_ROUTE_EVALUATION_PHYSICAL_CLOSURE"
        or prior_evaluation_physical.get("historical_checkpoint_files_rehashed") != 0
    ):
        raise ValueError("accepted endpoint-02048 lineage changed")
    for label, value in (
        ("prior acceptance", prior_acceptance),
        ("prior result", prior_result),
        ("prior physical closure", prior_physical),
        ("prior evaluation acceptance", prior_evaluation_acceptance),
        ("prior evaluation physical closure", prior_evaluation_physical),
    ):
        false_flags(value, label)
    return {
        "capture_config": capture_config,
        "capture_acceptance_path": capture_acceptance_path,
        "capture_result_path": capture_result_path,
        "capture_physical_path": capture_physical_path,
        "source_manifest_path": source_manifest_path,
        "training_source_path": training_source_path,
        "review_path": review_path,
        "training_approval_path": training_approval_path,
        "prior_acceptance_path": prior_acceptance_path,
        "prior_result_path": prior_result_path,
        "prior_physical_path": prior_physical_path,
        "starting_metadata_path": starting_metadata_path,
        "starting_metadata": starting_metadata,
        "target_manifest_path": target_manifest_path,
        "target_manifest": target_manifest,
        "prior_evaluation_acceptance_path": prior_evaluation_acceptance_path,
        "prior_evaluation_physical_path": prior_evaluation_physical_path,
    }


def protocol(resolved: Mapping[str, Any]) -> dict[str, Any]:
    fit_path = FIT / "protocol-h100-v1.json"
    if digest(fit_path) != FIT_CONFIG_SHA256:
        raise ValueError("accepted helper config changed")
    fit = load_json(fit_path)
    helper_names = (
        "resource_guard", "roster_runtime", "mesh_adapter", "mesh_architectures",
        "mesh_rendering", "continuation_scoring", "transfer_runtime",
        "selected_layer_training", "objective_switch", "train_core",
    )
    helpers = {name: fit["helpers"][name] for name in helper_names}
    helpers["fit_probe"] = fit["code"]["driver"]
    capture = resolved["capture_config"]
    metadata = resolved["starting_metadata"]
    staged = metadata_sources(resolved)
    metadata_bindings = {
        name: binding(path, REMOTE / staged_name)
        for name, (path, staged_name) in staged.items()
        if name != "starting_adapter_manifest"
    }
    metadata_bindings["starting_adapter_manifest"] = value_binding(
        resolved["starting_metadata"]["adapter_manifest"], REMOTE / "starting-adapter-manifest.json"
    )
    return {
        "schema": "olmo-granite-coverage-extension-training-config/v1",
        "worker_id": "h100", "seed": 2026100222,
        "helpers": helpers,
        **metadata_bindings,
        "starting_checkpoint": metadata["checkpoint"],
        "manifest": capture["manifest"],
        "code": {
            "driver": binding(STUDY / "train_phase.py", REMOTE / "train_phase.py"),
            "launcher": binding(STUDY / "launch_training.py", REMOTE / "launch_training.py"),
        },
        "cuda": capture["cuda"], "lock": capture["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 5400, "inner_timeout_seconds": 5280,
        "models": {
            "source": {
                key: fit["models"]["source"][key]
                for key in ("identity", "load_dtype", "execution_dtype")
            },
            "target": {
                key: fit["models"]["target"][key]
                for key in (
                    "identity", "artifact_manifest_sha256", "load_dtype", "execution_dtype"
                )
            },
        },
        "dimensions": fit["dimensions"],
        "training": {
            "updates": 2048, "epochs": 1, "cases": 2048,
            "objective": "pure_kl", "scored_tokens": 64,
            "prior_updates": 2048, "added_updates": 2048,
            "cumulative_updates": 4096, "optimizer_steps": 2048,
            "fresh_optimizer": True, "optimizer_state_resumed": False,
        },
        "tensor_budget": {
            "endpoint_bytes_maximum": 1 << 30, "disk_reserve_bytes": 30 << 30,
        },
        "flags": FLAGS,
    }


def metadata_sources(resolved: Mapping[str, Any]) -> dict[str, tuple[Path, str]]:
    return {
        "data": (STUDY / "data-v1/cases-v1.json", "cases-v1.json"),
        "data_readiness": (
            STUDY / "data-v1/data-readiness-v1.json", "data-readiness-v1.json"
        ),
        "capture_acceptance": (
            resolved["capture_acceptance_path"], "capture-independent-acceptance-v1.json"
        ),
        "capture_result": (resolved["capture_result_path"], "capture-result.json"),
        "capture_physical_closure": (
            resolved["capture_physical_path"], "capture-physical-closure-v1.json"
        ),
        "source_manifest": (
            resolved["source_manifest_path"], "source-combined-manifest.json"
        ),
        "training_source_manifest": (
            resolved["training_source_path"], "training-source-manifest-v1.json"
        ),
        "prior_training_acceptance": (
            resolved["prior_acceptance_path"], "prior-training-acceptance-v1.json"
        ),
        "prior_training_result": (
            resolved["prior_result_path"], "prior-training-result.json"
        ),
        "prior_training_physical_closure": (
            resolved["prior_physical_path"], "prior-training-physical-closure-v1.json"
        ),
        "prior_evaluation_acceptance": (
            resolved["prior_evaluation_acceptance_path"],
            "prior-evaluation-acceptance-v1.json",
        ),
        "prior_evaluation_physical_closure": (
            resolved["prior_evaluation_physical_path"],
            "prior-evaluation-physical-closure-v1.json",
        ),
        "starting_checkpoint_metadata": (
            resolved["starting_metadata_path"], "starting-checkpoint-metadata.json"
        ),
        "starting_adapter_manifest": (
            ROOT / "starting-adapter-manifest.json", "starting-adapter-manifest.json"
        ),
        "accepted_target_model_manifest": (
            resolved["target_manifest_path"], "accepted-target-model-manifest.json"
        ),
        "plan": (STUDY / "PLAN.md", "PLAN.md"),
        "plan_approval": (
            resolved["training_approval_path"], "training-plan-approval-v1.json"
        ),
    }


def build() -> dict[str, Any]:
    if any((ROOT / name).exists() for name in ("upload-v1", "protocol-h100-v1.json", "code-config-data-v1.tar.gz")):
        raise FileExistsError("immutable training bundle already exists")
    resolved = inputs()
    starting_manifest_path = ROOT / "starting-adapter-manifest.json"
    write(starting_manifest_path, resolved["starting_metadata"]["adapter_manifest"])
    config = protocol(resolved)
    config_path = ROOT / "protocol-h100-v1.json"
    write(config_path, config)
    sources = [
        (STUDY / "train_phase.py", "train_phase.py"),
        (STUDY / "launch_training.py", "launch_training.py"),
        (config_path, "protocol-h100-v1.json"),
        *((path, name) for path, name in metadata_sources(resolved).values()),
        (resolved["review_path"], "training-code-review-v1.json"),
    ]
    names = [name for _path, name in sources]
    if len(names) != len(set(names)):
        raise ValueError("flat training payload filename collision")
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for source, name in sources:
        shutil.copyfile(source, stage / name)
    files = {name: binding(stage / name, REMOTE / name) for name in names}
    manifest = {
        "schema": "selected-layer-upload/v1", "remote_directory": str(REMOTE),
        "contains_tensors": False, "files": files,
    }
    manifest_path = ROOT / "upload-manifest-v1.json"
    write(manifest_path, manifest)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with archive.open("xb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as tar:
            for name in names:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with (stage / name).open("rb") as stream:
                    tar.addfile(info, stream)
    return {
        "config": binding(config_path, REMOTE / config_path.name),
        "manifest": binding(manifest_path, REMOTE_ROOT / manifest_path.name),
        "archive": binding(archive, REMOTE_ROOT / archive.name),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    resolved = inputs()
    if args.preview:
        print(json.dumps(protocol(resolved), indent=2, sort_keys=True))
    else:
        print(json.dumps(build(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
