"""Build the metadata-only payload for the fixed repeat-pass training phase.

The builder never reads source or checkpoint tensors.  It packages reviewed
code and accepted metadata, while leaving every tensor as a stat-bound remote
reference.  Fresh DEV and historical training acceptance must exist before any immutable build output is
created.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import stat
import json
from pathlib import Path
import tarfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
BASE = STUDY.parent
REFERENCE = BASE / "qwen-granite-coverage-960-v1"
CAPTURE = REFERENCE / "capture-v1"
PRIOR = REFERENCE / "training-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/training-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
PLAN_SHA256 = "701cb2d744bfe91d447b77858596edc03e960ff06e920971b0eed9698871a1f0"
DATA_SHA256 = "cc39767390ea57e4c7c77fd7faa6765220418821b19bc9cbb818e3361ea19db8"
START_SHA256 = "c93b2718ce7fe98ff2cfaaccff768fb31ab316e6dd058bd376b1e128f6c4e27f"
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
CODE = {
    "driver": "training_phase.py",
    "launcher": "launch_training.py",
    "collector": "collect_training.py",
}
REVIEWED_FILES = (
    *CODE.values(),
    "operate_training.py",
    "build_training_bundle.py",
)
HELPERS = (
    "resource_guard",
    "roster_runtime",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
)
TRAINING = {
    "updates": 960,
    "epochs": 1,
    "cases": 960,
    "objective": "pure_kl",
    "scored_tokens": 64,
    "prior_updates": 1536,
    "added_updates": 960,
    "cumulative_updates": 2496,
    "optimizer_steps": 960,
    "fresh_optimizer": True,
    "optimizer_state_resumed": False,
}
TENSOR_BUDGET = {
    "endpoint_bytes_maximum": 1 << 30,
    "endpoint_serialized_bytes_maximum": 308_207_968,
    "minimum_free_bytes": 32_520_462_688,
    "disk_reserve_bytes": 30 << 30,
}


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    """Read one regular file once and bind exactly the bytes returned."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"missing regular evidence: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"missing regular evidence: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 8 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        current = path.lstat()
    except OSError as error:
        raise ValueError(f"evidence changed while reading: {path}") from error
    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_mtime_ns, value.st_size)
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError(f"evidence changed while reading: {path}")
    raw = b"".join(chunks)
    if len(raw) != after.st_size:
        raise ValueError(f"evidence changed while reading: {path}")
    return raw, {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def sources() -> dict[str, tuple[Path, str]]:
    retrieved = CAPTURE / "retrieved-capture-v1/run-v1"
    prior_retrieved = PRIOR / "retrieved-training-v1/run-v1"
    return {
        "data": (REFERENCE / "data-v1/cases-v1.json", "cases-v1.json"),
        "data_readiness": (REFERENCE / "data-v1/data-readiness-v1.json", "data-readiness-v1.json"),
        "capture_acceptance": (CAPTURE / "capture-independent-acceptance-v1.json", "capture-independent-acceptance-v1.json"),
        "capture_result": (retrieved / "result.json", "capture-result.json"),
        "capture_physical_closure": (CAPTURE / "capture-physical-closure-v1.json", "capture-physical-closure-v1.json"),
        "source_manifest": (retrieved / "source/combined-manifest.json", "source-combined-manifest.json"),
        "training_source_manifest": (PRIOR / "training-source-manifest-v1.json", "training-source-manifest-v1.json"),
        "quartile_clarification": (REFERENCE / "quartile-clarification-v1.json", "quartile-clarification-v1.json"),
        "prior_training_acceptance": (PRIOR / "training-independent-acceptance-v1.json", "prior-training-acceptance-v1.json"),
        "prior_training_result": (prior_retrieved / "result.json", "prior-training-result.json"),
        "prior_training_physical_closure": (PRIOR / "training-physical-closure-v1.json", "prior-training-physical-closure-v1.json"),
        "starting_checkpoint_metadata": (prior_retrieved / "training/adapter-endpoint-01536.json", "starting-checkpoint-metadata.json"),
        "seeded_control_metadata": (BASE / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1/run-v1/training/adapter-seeded-untrained.json", "seeded-control-metadata.json"),
        "accepted_target_model_manifest": (prior_retrieved / "model-before.json", "accepted-target-model-manifest.json"),
        "prospective_inputs": (STUDY / "prospective-inputs-v1.json", "prospective-inputs-v1.json"),
        "fresh_dev_cases": (STUDY / "data-v1/fresh-dev-cases-v1.json", "fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": (STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json", "fresh-dev-independent-acceptance-v1.json"),
        "plan": (STUDY / "PLAN.md", "PLAN.md"),
        "plan_approval": (STUDY / "prospective-plan-review-v1.json", "prospective-plan-review-v1.json"),
    }


def encoded(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping) and isinstance(right, Mapping)
        and type(left.get("bytes")) is int
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def false_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("qualification flags changed")


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            if path.suffix in {".pt", ".bin", ".safetensors"}:
                raise ValueError("tensor payload forbidden")
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def read(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    paths = sources()
    # Check new DEV acceptance before doing any build work or creating outputs.
    candidate = read(paths["fresh_dev_cases"][0])
    accepted = read(paths["fresh_dev_acceptance"][0])
    false_flags(accepted)
    rows = candidate.get("cases")
    if (
        candidate.get("schema") != "qwen-granite-repeat-pass-fresh-dev-preparation/v1"
        or not isinstance(rows, list) or len(rows) != 64
        or len({row.get("id") for row in rows}) != 64
        or len({row.get("article_sha256") for row in rows}) != 64
        or candidate.get("case_ids") != [row.get("id") for row in rows]
        or accepted.get("schema") != "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or accepted.get("approved") is not True
        or accepted.get("final_dev_frozen") is not True
        or accepted.get("cases") != 64
        or accepted.get("ordered_case_ids_sha256") != candidate.get("case_ids_sha256")
        or not same(accepted.get("candidate"), snapshot(paths["fresh_dev_cases"][0])[1])
    ):
        raise ValueError("frozen fresh DEV is not independently accepted")
    values = {key: read(path) for key, (path, _) in paths.items() if key != "plan"}
    prospective = values["prospective_inputs"]
    approval = values["plan_approval"]
    if (
        snapshot(paths["plan"][0])[1]["sha256"] != PLAN_SHA256
        or snapshot(paths["prospective_inputs"][0])[1]["sha256"]
        != "ec9284227dc713d200c4bd518fd0c52f0da91beb5653283e46d1a9bc2dbdcf7e"
        or approval.get("schema") != "qwen-granite-repeat-pass-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), snapshot(paths["plan"][0])[1])
        or not same(approval.get("prospective_inputs"), snapshot(paths["prospective_inputs"][0])[1])
    ):
        raise ValueError("approved repeat-pass plan changed")
    repository = BASE.parent.parent
    for expected in prospective["accepted_evidence_bindings"].values():
        if not same(expected, snapshot(repository / expected["path"])[1]):
            raise ValueError("accepted prospective evidence changed")
    review = read(ROOT / "training-code-review-v1.json")
    false_flags(review)
    if (
        review.get("schema") != "qwen-granite-repeat-pass-training-code-review/v1"
        or review.get("verdict") != "APPROVE_REPEAT_PASS_TRAINING_IMPLEMENTATION"
        or review.get("approved") is not True
        or not set(REVIEWED_FILES) <= set(review.get("files", {}))
    ):
        raise ValueError("exact independent training code review missing")
    for name in REVIEWED_FILES:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("code changed after review: " + name)
    prior = read(PRIOR / "protocol-gh200-v1.json")
    prior_acceptance = values["prior_training_acceptance"]
    prior_result = values["prior_training_result"]
    prior_physical = values["prior_training_physical_closure"]
    if (
        prior_acceptance.get("schema") != "qwen-granite-coverage-960-training-independent-acceptance/v1"
        or prior_acceptance.get("verdict") != "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE"
        or prior_acceptance.get("approved") is not True
        or prior_result.get("schema") != "qwen-granite-coverage-960-training-result/v1"
        or prior_result.get("cumulative_updates") != 1536
        or prior_acceptance.get("config_sha256") != snapshot(PRIOR / "protocol-gh200-v1.json")[1]["sha256"]
        or prior_result.get("config_sha256") != prior_acceptance.get("config_sha256")
        or not same(prior_acceptance.get("result"), snapshot(paths["prior_training_result"][0])[1])
        or not same(prior_acceptance.get("physical_closure"), snapshot(paths["prior_training_physical_closure"][0])[1])
        or prior_physical.get("schema") != "qwen-granite-coverage-960-training-physical-closure/v1"
        or prior_physical.get("verdict") != "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE"
        or prior_physical.get("endpoint", {}).get("sha256") != START_SHA256
        or prior_physical.get("strict_zero_cleanup") is not True
        or prior_physical.get("historical_checkpoint_files_rehashed") != 0
        or not same(prior_physical.get("config"), snapshot(PRIOR / "protocol-gh200-v1.json")[1])
        or not same(prior_physical.get("result"), snapshot(paths["prior_training_result"][0])[1])
    ):
        raise ValueError("accepted endpoint1536 lineage changed")
    for key, value in values.items():
        if key != "accepted_target_model_manifest":
            false_flags(value)
    for key in ("data", "data_readiness", "source_manifest", "training_source_manifest", "quartile_clarification"):
        if not same(prior[key], snapshot(paths[key][0])[1]):
            raise ValueError("accepted TRAIN metadata changed: " + key)
    if snapshot(paths["data"][0])[1]["sha256"] != DATA_SHA256:
        raise ValueError("accepted TRAIN960 cases changed")
    start = values["starting_checkpoint_metadata"]
    seed = values["seeded_control_metadata"]
    if (
        start.get("schema") != "qwen-granite-coverage-960-training-checkpoint/v1"
        or start.get("label") != "endpoint-01536" or start.get("step") != 1536
        or start.get("checkpoint") != prior_physical.get("endpoint")
        or seed.get("label") != "seeded-untrained" or seed.get("step") != 0
        or seed.get("checkpoint") != prior["seeded_control_checkpoint"]
        or not same(prior_result.get("model_before"), snapshot(paths["accepted_target_model_manifest"][0])[1])
    ):
        raise ValueError("starting/control/model lineage changed")
    payload = {name: snapshot(path)[0] for path, name in paths.values()}
    payload.update({name: snapshot(ROOT / name)[0] for name in (*CODE.values(), "training-code-review-v1.json")})
    return {"paths": paths, "values": values, "prior": prior, "payload": payload}


def protocol(resolved: Mapping[str, Any]) -> dict[str, Any]:
    prior, values, payload = resolved["prior"], resolved["values"], resolved["payload"]
    return {
        "schema": "qwen-granite-repeat-pass-training-config/v1",
        "worker_id": "gh200", "seed": 2026100222,
        "helpers": {key: prior["helpers"][key] for key in HELPERS},
        **{key: binding(payload[name], REMOTE / name) for key, (_, name) in resolved["paths"].items()},
        "starting_checkpoint": values["starting_checkpoint_metadata"]["checkpoint"],
        "seeded_control_checkpoint": values["seeded_control_metadata"]["checkpoint"],
        "starting_adapter_manifest": binding(encoded(values["starting_checkpoint_metadata"]["adapter_manifest"]), REMOTE / "starting-adapter-manifest.json"),
        "seeded_control_manifest": binding(encoded(values["seeded_control_metadata"]["adapter_manifest"]), REMOTE / "seeded-control-manifest.json"),
        "manifest": prior["manifest"], "models": prior["models"],
        "dimensions": prior["dimensions"], "training": TRAINING,
        "tensor_budget": TENSOR_BUDGET,
        "code": {key: binding(payload[name], REMOTE / name) for key, name in CODE.items()},
        "cuda": prior["cuda"], "lock": prior["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 3600, "inner_timeout_seconds": 3480, "flags": FLAGS,
    }


def build() -> dict[str, Any]:
    names = ("upload-v1", "protocol-gh200-v1.json", "upload-manifest-v1.json", "code-config-data-v1.tar.gz", "bundle-build-receipt-v1.json")
    if any((ROOT / name).exists() or (ROOT / name).is_symlink() for name in names):
        raise FileExistsError("immutable build output already exists")
    resolved = inputs()
    config = protocol(resolved)
    payload = dict(resolved["payload"])
    payload.update({
        "starting-adapter-manifest.json": encoded(resolved["values"]["starting_checkpoint_metadata"]["adapter_manifest"]),
        "seeded-control-manifest.json": encoded(resolved["values"]["seeded_control_metadata"]["adapter_manifest"]),
        "protocol-gh200-v1.json": encoded(config),
    })
    if len(payload) != len(resolved["paths"]) + len(CODE) + 4 or len(payload) > 40:
        raise ValueError("payload collision or transport inventory limit")
    if any(Path(name).name != name or Path(name).suffix in {".pt", ".bin", ".safetensors"} for name in payload):
        raise ValueError("flat metadata-only payload required")
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in payload.items():
        with (stage / name).open("xb") as stream:
            stream.write(raw)
    with (ROOT / "protocol-gh200-v1.json").open("xb") as stream:
        stream.write(payload["protocol-gh200-v1.json"])
    manifest = {"schema": "selected-layer-upload/v1", "remote_directory": str(REMOTE), "contains_tensors": False, "files": {name: binding(raw, REMOTE / name) for name, raw in payload.items()}}
    manifest_raw = encoded(manifest)
    with (ROOT / "upload-manifest-v1.json").open("xb") as stream:
        stream.write(manifest_raw)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with archive.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as bundle:
            for name, raw in sorted(payload.items()):
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                info.mode = 0o644
                bundle.addfile(info, io.BytesIO(raw))
    archive_bound = read_bound(archive)[1]
    receipt = {"schema": "qwen-granite-repeat-pass-training-bundle/v1", "config": binding(payload["protocol-gh200-v1.json"], ROOT / "protocol-gh200-v1.json"), "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"), "archive": archive_bound, "contains_tensors": False, "files": len(payload), **FLAGS}
    with (ROOT / "bundle-build-receipt-v1.json").open("xb") as stream:
        stream.write(encoded(receipt))
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
