"""Build the immutable metadata/code payload for the Qwen generalization probe."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
FIT = STUDY / "qwen-granite-adapter-fit-map-retry-v1"
DATA_STUDY = STUDY / "olmo-granite-coverage-extension-v1"
REMOTE_ROOT = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-generalization-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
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
HELPERS = (
    "resource_guard.py",
    "roster_runtime.py",
    "mesh_architectures.py",
    "mesh_rendering.py",
    "continuation_scoring.py",
    "mesh_adapter.py",
    "transfer_controls.py",
    "transfer_runtime.py",
    "selected_layer_training.py",
    "fit_probe.py",
)
CHECKPOINT_NAMES = (
    "adapter-initialized-start.json",
    "adapter-fit-endpoint.json",
    "adapter-seeded-untrained.json",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def binding(path: Path, remote: PurePosixPath | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular input: {path}")
    return {
        "path": str(remote or path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"not an object: {path}")
    return value


def sources() -> dict[str, Path]:
    result = {
        "eval_phase.py": ROOT / "eval_phase.py",
        "launch_evaluation.py": ROOT / "launch_evaluation.py",
        "compare_generalization.py": ROOT / "compare_generalization.py",
        "evaluate_generalization.py": ROOT / "evaluate_generalization.py",
        "PLAN.md": ROOT / "PLAN.md",
        "prospective-plan-record-v1.json": ROOT / "prospective-plan-record-v1.json",
        "cases-v1.json": DATA_STUDY / "data-v1/cases-v1.json",
        "fit-cases-v1.json": FIT / "cases-v1.json",
        "fit-acceptance-v1.json": FIT / "independent-acceptance-v1.json",
        "fit-result.json": FIT / "retrieved-v1/run-v1/result.json",
        "fit-physical-closure-v1.json": FIT / "physical-closure-v1.json",
        "checkpoint-inventory.json": FIT
        / "retrieved-v1/run-v1/training/checkpoint-inventory.json",
        "checkpoint-stat-identities-v1.json": ROOT
        / "checkpoint-stat-identities-v1.json",
        "roster-manifest-v1.json": FIT / "upload-v1/roster-manifest-v1.json",
    }
    for name in CHECKPOINT_NAMES:
        result[name] = FIT / "retrieved-v1/run-v1/training" / name
    for name in HELPERS:
        result[name] = FIT / "upload-v1" / name
    return result


def protocol() -> dict[str, Any]:
    src = sources()
    fit_config = read(FIT / "protocol-gh200-v1.json")
    inventory = read(src["checkpoint-inventory.json"])
    checkpoints = {row["label"]: row for row in inventory["records"]}
    staged = {name: binding(path, REMOTE / name) for name, path in src.items()}
    if (
        staged["PLAN.md"]["sha256"]
        != "420d44399835ac44657ac09f7826f8a35934aaa4da73a8cbd44a06dd099b6336"
    ):
        raise ValueError("frozen plan changed")
    if (
        staged["cases-v1.json"]["sha256"]
        != "349df740d1fea4ca2a0bfb42afc34ccc9801e7e306efe051664fe8c62347d5fb"
    ):
        raise ValueError("frozen DEV data changed")
    if (
        staged["selected_layer_training.py"]["sha256"]
        != "a93dc942903284e0bd0f36b02ee236f57ecaa68d7e8408d653d55f2edb2d55aa"
    ):
        raise ValueError("corrected selected-layer helper changed")
    metadata = {
        "initialized_start": (
            "initialized_checkpoint",
            "initialized_metadata",
            "initialized-start",
            "adapter-initialized-start.json",
        ),
        "fit_endpoint": (
            "endpoint_checkpoint",
            "endpoint_metadata",
            "fit-endpoint",
            "adapter-fit-endpoint.json",
        ),
        "seeded_untrained": (
            "seeded_checkpoint",
            "seeded_metadata",
            "seeded-untrained",
            "adapter-seeded-untrained.json",
        ),
    }
    config: dict[str, Any] = {
        "schema": "qwen-granite-generalization-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": {name[:-3]: staged[name] for name in HELPERS},
        "data": staged["cases-v1.json"],
        "fit_data": staged["fit-cases-v1.json"],
        "fit_acceptance": staged["fit-acceptance-v1.json"],
        "fit_result": staged["fit-result.json"],
        "fit_physical_closure": staged["fit-physical-closure-v1.json"],
        "checkpoint_inventory": staged["checkpoint-inventory.json"],
        "checkpoint_stat_identities": staged["checkpoint-stat-identities-v1.json"],
        "plan": staged["PLAN.md"],
        "plan_record": staged["prospective-plan-record-v1.json"],
        "manifest": staged["roster-manifest-v1.json"],
        "code": {
            "driver": staged["eval_phase.py"],
            "launcher": staged["launch_evaluation.py"],
            "comparator": staged["compare_generalization.py"],
            "postprocessor": staged["evaluate_generalization.py"],
        },
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "external_owner_baseline": [],
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "models": fit_config["models"],
        "dimensions": {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 40,
            "target_width": 2048,
            "rank": 256,
            "residual_rank": 64,
        },
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {
            "source_prefix_tokens": 26322,
            "source_raw_bytes": 7762673664,
            "native_raw_bytes": 805421056,
            "raw_bytes": 8568094720,
            "serialized_bytes_maximum": 9693339648,
            "new_files": 128,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": FLAGS,
    }
    for _label, (checkpoint_key, metadata_key, accepted, filename) in metadata.items():
        config[checkpoint_key] = checkpoints[accepted]["checkpoint"]
        config[metadata_key] = staged[filename]
    return config


def validate_readiness(
    config_sha: str, manifest_sha: str, archive_sha: str, manifest: dict[str, Any]
) -> None:
    path = ROOT / "independent-readiness-v1.json"
    review = read(path)
    expected = {
        "schema": "qwen-granite-generalization-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_GENERALIZATION_RUN",
        "approved": True,
        "config_sha256": config_sha,
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "driver_sha256": manifest["files"]["eval_phase.py"]["sha256"],
        "launcher_sha256": manifest["files"]["launch_evaluation.py"]["sha256"],
        "comparator_sha256": manifest["files"]["compare_generalization.py"][
            "sha256"
        ],
        "postprocessor_sha256": manifest["files"]["evaluate_generalization.py"][
            "sha256"
        ],
        **FLAGS,
    }
    if any(review.get(key) != value for key, value in expected.items()):
        raise ValueError("exact independent payload readiness missing")


def build(*, require_readiness: bool = True) -> dict[str, Any]:
    if any(
        (ROOT / name).exists()
        for name in (
            "upload-v1",
            "protocol-gh200-v1.json",
            "code-config-data-v1.tar.gz",
            "upload-manifest-v1.json",
        )
    ):
        raise FileExistsError("refusing to overwrite generalization payload")
    src = sources()
    config = protocol()
    config_path = ROOT / "protocol-gh200-v1.json"
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    src = {**src, "protocol-gh200-v1.json": config_path}
    upload = ROOT / "upload-v1"
    upload.mkdir()
    for name, path in src.items():
        (upload / name).write_bytes(path.read_bytes())
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {name: binding(upload / name, REMOTE / name) for name in src},
    }
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as compressed,
    ):
        with tarfile.open(fileobj=compressed, mode="w") as tar:
            for name in src:
                raw = (upload / name).read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                tar.addfile(info, io.BytesIO(raw))
    config_sha, manifest_sha, archive_sha = (
        digest(config_path),
        digest(manifest_path),
        digest(archive),
    )
    if require_readiness:
        validate_readiness(config_sha, manifest_sha, archive_sha, manifest)
    receipt = {
        "config": binding(config_path, REMOTE / config_path.name),
        "manifest": binding(manifest_path, REMOTE_ROOT / manifest_path.name),
        "archive": binding(archive, REMOTE_ROOT / archive.name),
    }
    (ROOT / "bundle-build-receipt-v1.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
