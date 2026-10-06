"""Build the reviewed paired-training metadata/code payload without tensors."""

from __future__ import annotations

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
FEASIBILITY = STUDY / "feasibility-allocator42-v1"
PREDECESSOR = (
    STUDY.parent
    / "olmo-granite-selected-layer-comparison-v1/training-resource-contract-v1"
)
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/paired-training-v1"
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
CODE = {
    "driver": "training_phase.py",
    "launcher": "launch_training.py",
    "collector": "collect_training.py",
}
REVIEWED = (
    "training_phase.py",
    "test_training_phase.py",
    "collect_training.py",
    "test_collect_training.py",
    "exact_zero_gate.py",
    "build_training_bundle.py",
    "test_build_training_bundle.py",
    "operate_training.py",
    "test_operate_training.py",
    "launch_training.py",
    "test_launch_training.py",
)
AMENDMENT_SHA256 = "b767fb38b9642a8bb41f9701b08fc3813ef1d00fdcbeafbf457015bf21797dd5"
FEASIBILITY_ACCEPTANCE_SHA256 = (
    "dfeeaca34b82c5735c93ff1d05648614ca737dfb2ebf299fa105f351ffb555d2"
)
FEASIBILITY_CONFIG_SHA256 = (
    "16217c7c50a61d63c9888fa9abefb7424d491cc0c3a4bd7ac4eb28182a96440e"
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
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular file required")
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
            raise ValueError("file changed during read")
        return raw, binding(raw, path.absolute())
    finally:
        os.close(descriptor)


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " qualification flags changed")


def inputs() -> dict[str, Any]:
    paths = {
        "base_config": FEASIBILITY / "protocol-h100-v1.json",
        "predecessor_config": PREDECESSOR / "protocol-h100-v1.json",
        "paired_resource_amendment": ROOT / "RESOURCE-AMENDMENT.md",
        "paired_resource_review": ROOT / "resource-plan-review-v1.json",
        "feasibility_acceptance": FEASIBILITY
        / "feasibility-independent-acceptance-v1.json",
        "feasibility_result": FEASIBILITY
        / "retrieved-feasibility-allocator42-v1/run-v1/result.json",
        "feasibility_physical_closure": FEASIBILITY
        / "feasibility-allocator42-physical-closure-v1.json",
        "code_review": ROOT / "code-review-v1.json",
    }
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def document(key: str) -> dict[str, Any]:
        value = json.loads(snapshot(paths[key])[0])
        if not isinstance(value, dict):
            raise ValueError(key + " object required")
        return value

    values = {key: document(key) for key in paths if paths[key].suffix == ".json"}
    bindings = {key: snapshot(path)[1] for key, path in paths.items()}
    base = values["base_config"]
    amendment = snapshot(paths["paired_resource_amendment"])[1]
    review = values["paired_resource_review"]
    if (
        base.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-config/v1"
        or bindings["base_config"]["sha256"] != FEASIBILITY_CONFIG_SHA256
        or bindings["predecessor_config"]["sha256"]
        != "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d"
        or amendment["sha256"] != AMENDMENT_SHA256
        or review.get("schema")
        != "olmo-granite-two-source-gate-paired-resource-review/v1"
        or review.get("verdict") != "APPROVE_PAIRED_ALLOCATOR42_RESOURCE_CONTRACT"
        or review.get("approved") is not True
        or not same(review.get("amendment"), amendment)
        or not same(
            review.get("feasibility_acceptance"), bindings["feasibility_acceptance"]
        )
    ):
        raise ValueError("paired resource contract changed")
    false_flags(review, "paired resource review")
    acceptance = values["feasibility_acceptance"]
    result = values["feasibility_result"]
    closure = values["feasibility_physical_closure"]
    if (
        bindings["feasibility_acceptance"]["sha256"] != FEASIBILITY_ACCEPTANCE_SHA256
        or acceptance.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_ALLOCATOR42_FEASIBILITY_PHYSICAL_EVIDENCE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != FEASIBILITY_CONFIG_SHA256
        or result.get("config_sha256") != FEASIBILITY_CONFIG_SHA256
        or not same(closure.get("config"), bindings["base_config"])
        or not same(acceptance.get("result"), bindings["feasibility_result"])
        or not same(
            acceptance.get("physical_closure"),
            bindings["feasibility_physical_closure"],
        )
        or closure.get("schema")
        != "olmo-granite-two-source-gate-feasibility-allocator42-physical-closure/v1"
        or closure.get("verdict") != "PASS_ALLOCATOR42_FEASIBILITY_PHYSICAL_CLOSURE"
        or not same(closure.get("result"), bindings["feasibility_result"])
        or result.get("probe_count") != 4
        or result.get("forward_backward_passes") != 8
        or result.get("optimizer_steps") != 4
        or result.get("endpoints_written") != 0
        or result.get("strict_zero_each_probe") is not True
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("new_tensor_files_rehashed") != 0
    ):
        raise ValueError("accepted allocator42 feasibility changed")
    for label, value in (
        ("feasibility acceptance", acceptance),
        ("feasibility result", result),
        ("feasibility closure", closure),
    ):
        false_flags(value, label)
    code_review = values["code_review"]
    if (
        code_review.get("schema")
        != "olmo-granite-two-source-gate-paired-training-code-review/v1"
        or code_review.get("verdict") != "APPROVE_FIXED_PAIRED_TRAINING_CODE"
        or code_review.get("approved") is not True
        or set(code_review.get("files", {})) != set(REVIEWED)
        or not same(code_review.get("paired_resource_amendment"), amendment)
        or not same(
            code_review.get("paired_resource_review"),
            bindings["paired_resource_review"],
        )
        or not same(
            code_review.get("feasibility_acceptance"),
            bindings["feasibility_acceptance"],
        )
        or not same(
            code_review.get("feasibility_result"), bindings["feasibility_result"]
        )
        or not same(
            code_review.get("feasibility_physical_closure"),
            bindings["feasibility_physical_closure"],
        )
        or not same(
            code_review.get("predecessor_config"), bindings["predecessor_config"]
        )
    ):
        raise ValueError("paired training code review changed")
    false_flags(code_review, "paired training code review")
    for name in REVIEWED:
        if not same(code_review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("reviewed file changed: " + name)
    return {
        "paths": paths,
        "values": values,
        "bindings": bindings,
        "snapshots": snapshots,
    }


def protocol(
    resolved: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, bytes]]:
    paths = resolved["paths"]
    snapshots = resolved["snapshots"]
    base = resolved["values"]["base_config"]

    def raw(path: Path) -> bytes:
        return snapshots[path][0]

    staged_paths = {
        "predecessor-config.json": paths["predecessor_config"],
        "RESOURCE-AMENDMENT.md": paths["paired_resource_amendment"],
        "resource-plan-review-v1.json": paths["paired_resource_review"],
        "feasibility-independent-acceptance-v1.json": paths["feasibility_acceptance"],
        "feasibility-result.json": paths["feasibility_result"],
        "feasibility-physical-closure.json": paths["feasibility_physical_closure"],
        "code-review-v1.json": paths["code_review"],
    }
    sources = {name: raw(path) for name, path in staged_paths.items()}
    for name in (*CODE.values(), "exact_zero_gate.py"):
        sources[name] = raw(ROOT / name)

    def staged(name: str) -> dict[str, Any]:
        return binding(sources[name], REMOTE / name)

    config = {key: value for key, value in base.items() if key != "probes"}
    config.update(
        schema="olmo-granite-two-source-gate-paired-training-config/v1",
        predecessor_config=staged("predecessor-config.json"),
        paired_resource_amendment=staged("RESOURCE-AMENDMENT.md"),
        paired_resource_review=staged("resource-plan-review-v1.json"),
        feasibility_acceptance=staged("feasibility-independent-acceptance-v1.json"),
        feasibility_result=staged("feasibility-result.json"),
        feasibility_physical_closure=staged("feasibility-physical-closure.json"),
        helpers={**base["helpers"], "exact_zero_gate": staged("exact_zero_gate.py")},
        code={key: staged(name) for key, name in CODE.items()},
        cuda={
            **base["cuda"],
            "allocator_limit_bytes": 42 << 30,
            "process_ceiling_bytes": 43 << 30,
        },
        training={
            "arms": [
                "contemporaneous_primary_pure_kl",
                "two_source_scalar_gate_pure_kl",
            ],
            "updates_per_arm": 2048,
            "total_updates": 4096,
            "epochs_per_arm": 1,
            "cases": 2048,
            "objective": "pure_kl",
            "scored_tokens": 64,
        },
        tensor_budget={
            "endpoint_bytes_maximum": 1 << 30,
            "endpoint_files": 2,
            "metadata_bytes_maximum": 512 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
        output_root=str(REMOTE_ROOT / "attempt-v1"),
        timeout_seconds=7200,
        inner_timeout_seconds=6960,
        flags=FLAGS,
    )
    return config, sources


def write_exclusive(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def build() -> dict[str, Any]:
    outputs = (
        ROOT / "upload-v1",
        ROOT / "protocol-h100-v1.json",
        ROOT / "upload-manifest-v1.json",
        ROOT / "code-config-data-v1.tar.gz",
    )
    if any(path.exists() or path.is_symlink() for path in outputs):
        raise FileExistsError("paired training bundle output already exists")
    config, sources = protocol(inputs())
    config_raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    sources["protocol-h100-v1.json"] = config_raw
    write_exclusive(ROOT / "protocol-h100-v1.json", config_raw)
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in sources.items():
        write_exclusive(stage / name, raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(sources.items())
        },
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    write_exclusive(ROOT / "upload-manifest-v1.json", manifest_raw)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as output,
        gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        for name, raw in sorted(sources.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(raw))
    return {
        "config": binding(config_raw, REMOTE / "protocol-h100-v1.json"),
        "manifest": binding(manifest_raw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), REMOTE_ROOT / archive.name),
        "files": len(sources),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
