"""Build the frozen selected-layer DEV evaluation after both routes are accepted."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping

STUDY = Path(__file__).resolve().parent.parent
ROOT = STUDY / "evaluation-v1"
REMOTE_ROOT = Path("/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/evaluation-v1")
REMOTE = REMOTE_ROOT / "code-v1"
FLAGS = {name: False for name in ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")}
CODE_FILES = {
    "driver": "eval_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
    "operator": "operate_evaluation.py",
    "comparator": "compare_selected_layers.py",
    "builder": "build_bundle.py",
}
EXPECTED_FILES = frozenset({
    "PLAN.md", "accepted_target_model_manifest.json", "baseline_evaluation_acceptance.json",
    "baseline_evaluation_config.json", "baseline_evaluation_physical_closure.json",
    "baseline_evaluation_result.json", "baseline_training_acceptance.json",
    "baseline_training_physical_closure.json", "baseline_training_result.json",
    "build_bundle.py", "calibration_acceptance.json", "calibration_physical_closure.json",
    "calibration_result.json", "capture_acceptance.json", "capture_physical_closure.json",
    "capture_result.json", "checkpoint_stat_identities.json", "collect_evaluation.py",
    "compare_selected_layers.py", "continuation_scoring.py", "eval_phase.py", "fit_probe.py",
    "fresh_dev_acceptance.json", "fresh_dev_cases.json", "initialization_acceptance.json",
    "initialization_physical_closure.json", "initialization_result.json", "launch_evaluation.py",
    "manifest.json", "mesh_adapter.py", "mesh_architectures.py", "mesh_rendering.py",
    "normalized_depth_metadata.json", "normalized_depth_seeded_control_proof.json",
    "normalized_depth_seeded_metadata.json", "operate_evaluation.py", "plan_approval.json",
    "primary_monotone_metadata.json", "primary_monotone_seeded_control_proof.json",
    "primary_monotone_seeded_metadata.json", "prospective_inputs.json", "protocol-h100-v1.json",
    "resource_guard.py", "roster_runtime.py", "selected_layer_training.py", "source_manifest.json",
    "training_acceptance.json", "training_physical_closure.json", "training_result.json",
    "transfer_controls.py", "transfer_runtime.py",
})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required regular metadata missing: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"metadata is not an object: {path}")
    return value


def same(left: Any, right: Mapping[str, Any]) -> bool:
    return isinstance(left, Mapping) and left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get("sha256")


def local_binding(path: Path, remote_name: str | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.suffix == ".pt":
        raise ValueError(f"metadata/code file required: {path}")
    return {"path": str(REMOTE / (remote_name or path.name)), "bytes": path.stat().st_size, "sha256": digest(path)}


def _accepted(prefix: str, directory: Path, result_rel: str, acceptance_name: str,
              physical_name: str, result_schema: str, acceptance_schema: str,
              physical_schema: str, verdict: str) -> dict[str, Path]:
    paths = {
        f"{prefix}_acceptance": directory / acceptance_name,
        f"{prefix}_result": directory / result_rel,
        f"{prefix}_physical_closure": directory / physical_name,
    }
    acceptance = read(paths[f"{prefix}_acceptance"])
    result = read(paths[f"{prefix}_result"])
    physical = read(paths[f"{prefix}_physical_closure"])
    result_ref = local_binding(paths[f"{prefix}_result"])
    physical_ref = local_binding(paths[f"{prefix}_physical_closure"])
    if (
        acceptance.get("schema") != acceptance_schema
        or acceptance.get("verdict") != verdict
        or acceptance.get("approved") is not True
        or result.get("schema") != result_schema
        or physical.get("schema") != physical_schema
        or not same(acceptance.get("result"), result_ref)
        or not same(acceptance.get("physical_closure"), physical_ref)
        or not same(physical.get("result"), result_ref)
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError(f"{prefix} is not independently accepted")
    for record in (acceptance, result, physical):
        if any(record.get(key) is not value for key, value in FLAGS.items()):
            raise ValueError(f"{prefix} flags changed")
    return paths


def inputs() -> dict[str, Path]:
    capture = STUDY / "capture-v1"
    training = STUDY / "training-resource-contract-v1"
    training_retrieval = "retrieved-training-resource-contract-v1/run-v1"
    initialization = STUDY / "initialization-trace-retry-v1"
    calibration = STUDY / "calibration-v1"
    route = STUDY.parent / "olmo-granite-route-v1"
    fit = STUDY.parent / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1"
    baseline_train = route / "training-admission-retry-v1"
    baseline_eval = route / "evaluation-manifest-device-retry-v1"
    files: dict[str, Path] = {
        "fresh_dev_cases": STUDY / "fresh-dev-candidate-repair-v1.json",
        "fresh_dev_acceptance": STUDY / "fresh-dev-independent-acceptance-v1.json",
        "source_manifest": capture / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "normalized_depth_metadata": baseline_train / "retrieved-training-v1/run-v1/training/adapter-endpoint-02048.json",
        "primary_monotone_metadata": training / training_retrieval / "training/adapter-endpoint-primary-monotone-02048.json",
        "normalized_depth_seeded_metadata": fit / "training/adapter-seeded-untrained.json",
        "normalized_depth_seeded_control_proof": fit / "initialization/seeded-control-proof.json",
        "primary_monotone_seeded_metadata": initialization / "retrieved-initialization-v1/run-v1/initialization/adapter-seeded-untrained.json",
        "primary_monotone_seeded_control_proof": initialization / "retrieved-initialization-v1/run-v1/initialization/seeded-control-proof.json",
        "accepted_target_model_manifest": training / training_retrieval / "model-before.json",
        "checkpoint_stat_identities": ROOT / "checkpoint-stat-identities-v1.json",
        "manifest": STUDY.parent / "native-relative-transfer-v1/roster-manifest-v1.json",
        "plan": STUDY / "PLAN.md",
        "prospective_inputs": STUDY / "prospective-inputs-v1.json",
        "plan_approval": STUDY / "prospective-plan-review-v1.json",
        "baseline_evaluation_config": baseline_eval / "protocol-h100-v1.json",
    }
    files.update(_accepted(
        "capture", capture, "retrieved-capture-v1/run-v1/result.json",
        "capture-independent-acceptance-v1.json", "capture-physical-closure-v1.json",
        "olmo-granite-selected-layer-source-capture-result/v1",
        "olmo-granite-selected-layer-source-capture-independent-acceptance/v1",
        "olmo-granite-selected-layer-source-capture-physical-closure/v1",
        "ACCEPT_VALID_SELECTED_LAYER_SOURCE_CAPTURE",
    ))
    files.update(_accepted(
        "training", training, f"{training_retrieval}/result.json",
        "training-independent-acceptance-v1.json", "training-physical-closure-v1.json",
        "olmo-granite-selected-layer-training-result/v1",
        "olmo-granite-selected-layer-training-independent-acceptance/v1",
        "olmo-granite-selected-layer-training-physical-closure/v1",
        "ACCEPT_VALID_SELECTED_LAYER_TRAINING_PHASE",
    ))
    files.update(_accepted(
        "initialization", initialization, "retrieved-initialization-v1/run-v1/result.json",
        "initialization-independent-acceptance-v1.json", "initialization-physical-closure-v1.json",
        "olmo-granite-selected-layer-initialization-result/v1",
        "olmo-granite-selected-layer-initialization-independent-acceptance/v1",
        "olmo-granite-selected-layer-initialization-physical-closure/v1",
        "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION",
    ))
    files.update(_accepted(
        "calibration", calibration, "retrieved-calibration-v1/run-v1/result.json",
        "calibration-independent-acceptance-v1.json", "calibration-physical-closure-v1.json",
        "olmo-granite-selected-layer-calibration-result/v1",
        "olmo-granite-selected-layer-calibration-independent-acceptance/v1",
        "olmo-granite-selected-layer-calibration-physical-closure/v1",
        "ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION",
    ))
    files.update(_accepted(
        "baseline_training", baseline_train, "retrieved-training-v1/run-v1/result.json",
        "training-independent-acceptance-v1.json", "training-physical-closure-v1.json",
        "olmo-granite-route-training-result/v1",
        "olmo-granite-route-training-independent-acceptance/v1",
        "olmo-granite-route-training-physical-closure/v1",
        "ACCEPT_VALID_ROUTE_TRAINING_PHASE",
    ))
    files.update(_accepted(
        "baseline_evaluation", baseline_eval,
        "retrieved-evaluation-v1/run-v1/result.json",
        "evaluation-independent-acceptance-v1.json",
        "evaluation-physical-closure-v1.json",
        "olmo-granite-route-evaluation-result/v1",
        "olmo-granite-route-evaluation-independent-acceptance/v1",
        "olmo-granite-route-evaluation-physical-closure/v1",
        "ACCEPT_VALID_ROUTE_EVALUATION_PHASE",
    ))
    for path in files.values():
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"required accepted input missing: {path}")
    return files


def helper_sources(baseline_config: Mapping[str, Any]) -> dict[str, Path]:
    sources = {}
    for name, record in baseline_config["helpers"].items():
        directory = (
            STUDY.parent / "olmo-granite-adapter-fit-v1/upload-v1"
            if name == "fit_probe"
            else STUDY.parent / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
        )
        path = directory / Path(record["path"]).name
        if not same(local_binding(path), record):
            raise ValueError(f"accepted baseline helper changed: {name}")
        sources[name] = path
    sources["selected_layer_training"] = STUDY / "selected_layer_training.py"
    return sources


def protocol(files: Mapping[str, Path]) -> dict[str, Any]:
    baseline_root = STUDY.parent / "olmo-granite-route-v1/evaluation-manifest-device-retry-v1"
    baseline_config = read(baseline_root / "protocol-h100-v1.json")
    initialization = read(files["initialization_result"])
    calibration = read(files["calibration_result"])
    primary_metadata = read(files["primary_monotone_metadata"])
    depth_metadata = read(files["normalized_depth_metadata"])
    depth_seeded_metadata = read(files["normalized_depth_seeded_metadata"])
    primary_seeded_metadata = read(files["primary_monotone_seeded_metadata"])
    mapping = calibration.get("mapping", {}).get("source_by_target")
    if not isinstance(mapping, list) or len(mapping) != 40:
        raise ValueError("accepted primary mapping changed")
    if initialization.get("mapping_sha256") != hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest():
        raise ValueError("initializer and calibration mapping differ")
    code = {name: local_binding(ROOT / filename) for name, filename in CODE_FILES.items() if name != "builder"}
    helpers = {name: local_binding(path) for name, path in helper_sources(baseline_config).items()}
    metadata = {key: local_binding(path, f"{key}.json" if path.suffix == ".json" else path.name) for key, path in files.items()}
    return {
        "schema": "olmo-granite-selected-layer-comparison-evaluation-config/v1",
        "worker_id": "h100", "seed": 2026100222,
        "helpers": helpers,
        **metadata,
        "primary_mapping": mapping,
        "normalized_depth_checkpoint": depth_metadata["checkpoint"],
        "primary_monotone_checkpoint": primary_metadata["checkpoint"],
        "normalized_depth_seeded_checkpoint": depth_seeded_metadata["checkpoint"],
        "primary_monotone_seeded_checkpoint": primary_seeded_metadata["checkpoint"],
        "comparator": code["comparator"],
        "code": {"driver": code["driver"], "launcher": code["launcher"]},
        "cuda": baseline_config["cuda"], "lock": baseline_config["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800, "inner_timeout_seconds": 1680,
        "models": baseline_config["models"],
        "dimensions": {"source_layers": 32, "source_width": 8192, "target_layers": 40, "target_width": 2048, "rank": 256, "residual_rank": 64},
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {"native_reference_bytes_maximum": 1 << 30, "disk_reserve_bytes": 30 << 30},
        "flags": FLAGS,
    }


def validate_review(config: Mapping[str, Any], review: Mapping[str, Any]) -> None:
    expected = {name: local_binding(ROOT / filename) for name, filename in CODE_FILES.items()}
    if (
        review.get("schema") != "olmo-granite-selected-layer-comparison-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_SELECTED_LAYER_HELD_OUT_EVALUATION_CODE"
        or review.get("approved") is not True
        or any(not same(review.get(name), value) for name, value in expected.items())
        or any(review.get(key) is not value for key, value in FLAGS.items())
        or review.get("config_sha256")
        != hashlib.sha256(
            (json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        ).hexdigest()
    ):
        raise ValueError("exact evaluation code review is missing")


def build() -> dict[str, Any]:
    files = inputs()
    config = protocol(files)
    review = read(ROOT / "evaluation-code-review-v1.json")
    validate_review(config, review)
    stage = ROOT / "upload-v1"
    root_protocol = ROOT / "protocol-h100-v1.json"
    if stage.exists():
        raise FileExistsError(stage)
    if root_protocol.exists():
        raise FileExistsError(root_protocol)
    stage.mkdir()
    staged: list[Path] = []
    try:
        for name, filename in CODE_FILES.items():
            source = ROOT / filename
            target = stage / filename
            shutil.copy2(source, target)
            staged.append(target)
        baseline_config = read(files["baseline_evaluation_config"])
        for source in helper_sources(baseline_config).values():
            target = stage / source.name
            if target.exists():
                continue
            shutil.copy2(source, target)
            staged.append(target)
        for key, source in files.items():
            target = stage / (f"{key}.json" if source.suffix == ".json" else source.name)
            shutil.copy2(source, target)
            staged.append(target)
        config_path = stage / "protocol-h100-v1.json"
        config_bytes = json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
        config_path.write_text(config_bytes)
        root_protocol.write_text(config_bytes)
        staged.append(config_path)
        if {path.name for path in staged} != EXPECTED_FILES or any(
            path.suffix not in {".py", ".json", ".md"} for path in staged
        ):
            raise ValueError("exact metadata-only upload inventory changed")
        archive = ROOT / "code-config-data-v1.tar.gz"
        with archive.open("xb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
                with tarfile.open(fileobj=zipped, mode="w") as tar:
                    for path in sorted(staged, key=lambda p: p.name):
                        info = tar.gettarinfo(str(path), arcname=path.name)
                        info.uid = info.gid = 0
                        info.uname = info.gname = ""
                        info.mtime = 0
                        with path.open("rb") as stream:
                            tar.addfile(info, stream)
        manifest = {
            "schema": "olmo-granite-selected-layer-comparison-evaluation-upload-manifest/v1",
            "remote_directory": str(REMOTE),
            "contains_tensors": False,
            "files": {p.name: local_binding(p) for p in staged},
            "archive": {
                "path": str(REMOTE_ROOT / archive.name),
                "bytes": archive.stat().st_size,
                "sha256": digest(archive),
            },
            **FLAGS,
        }
        (ROOT / "upload-manifest-v1.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return manifest
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        root_protocol.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    value = protocol(inputs()) if args.preview else build()
    print(json.dumps(value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
