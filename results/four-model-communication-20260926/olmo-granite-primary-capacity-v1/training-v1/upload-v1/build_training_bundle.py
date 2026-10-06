"""Build the reviewed metadata-only H100 primary-capacity training payload."""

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
FEASIBILITY = STUDY / "feasibility-source-contract-v2"
UPSTREAM = FEASIBILITY / "upload-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/training-v1"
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
PRODUCTION = (*CODE.values(), "build_training_bundle.py", "operate_training.py")
REVIEWED = PRODUCTION + (
    "test_training_phase.py",
    "test_collect_training.py",
    "test_build_training_bundle.py",
    "test_operate_training.py",
    "test_launch_training.py",
)
BASE_HELPERS = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "exact_zero_gate",
)
PINS = {
    "predecessor-config.json": "939b6321099eca1e7d80f3b462934c1bbd44e928eeb545fda5600b8492685b39",
    "feasibility-acceptance.json": "ca4aa3054c1c9f154c0d399419dbd73a2897000f1720c8da8314cf0bb88bc9e9",
    "feasibility-result.json": "8e57e2c9e2f06418972bb75a0a14098653dff884080708b83d2c05125fb6255e",
    "feasibility-physical-closure.json": "14f69071d13fefff737ec0218670042ed930a99b9debb8cfd5bd224908add4c2",
    "proposal.md": "eb3b9cd85842b8c4334ac2163952356b661fac5049d9dac0d407787e7d8a798c",
    "proposal-review.json": "80c7b838fc50711186ef5782c58b90444be9bbaaf372aff365150e36ed43e012",
    "serialization-bound-amendment.md": "e64cdb9e426f11ae75cb4c1ea0fc76949eb0eb961bf693624321bedf6012754d",
    "serialization-bound-review.json": "d88c791e983fc79acaa62703f9eb0113b9087c5c189bf606c4e02c06c2799b5d",
    "primary_capacity_adapter.py": "194d58adbfecf501f7f3102b940bd2ada5879b5233bf9563b00056b80bc201d3",
    "adapter-review.json": "eba6e292124c76d9320854e193a27ff6cd51f1742fe07af05b8675e61416a6ac",
}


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
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 8 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise ValueError("file changed during snapshot")
    return raw, binding(raw, path.absolute())


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def check_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError("nonqualification flags changed")


def file_sources() -> dict[str, Path]:
    sources = {
        "predecessor-config.json": FEASIBILITY / "protocol-h100-v1.json",
        "feasibility-acceptance.json": FEASIBILITY
        / "feasibility-independent-acceptance-v1.json",
        "feasibility-result.json": FEASIBILITY
        / "retrieved-feasibility-v1/run-v1/result.json",
        "feasibility-physical-closure.json": FEASIBILITY
        / "feasibility-v1-physical-closure-v1.json",
        "proposal.md": UPSTREAM / "proposal.md",
        "proposal-review.json": UPSTREAM / "proposal-review.json",
        "serialization-bound-amendment.md": UPSTREAM
        / "serialization-bound-amendment.md",
        "serialization-bound-review.json": UPSTREAM / "serialization-bound-review.json",
        "primary_capacity_adapter.py": UPSTREAM / "primary_capacity_adapter.py",
        "adapter-review.json": UPSTREAM / "adapter-review.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
        "helper-predecessor_phase.py": UPSTREAM / "probe_phase.py",
        "helper-primary_capacity_adapter.py": UPSTREAM
        / "helper-primary_capacity_adapter.py",
    }
    for name in PRODUCTION:
        sources[name] = ROOT / name
    for name in BASE_HELPERS:
        sources[f"helper-{name}.py"] = UPSTREAM / f"helper-{name}.py"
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
    for name, expected in PINS.items():
        if snapshot(sources[name])[1]["sha256"] != expected:
            raise ValueError("immutable input changed: " + name)
    predecessor = obj(sources["predecessor-config.json"])
    if (
        predecessor.get("schema")
        != "olmo-granite-primary-capacity-feasibility-config/v1"
        or predecessor.get("flags") != FLAGS
    ):
        raise ValueError("accepted predecessor changed")
    acceptance = obj(sources["feasibility-acceptance.json"])
    result = obj(sources["feasibility-result.json"])
    closure = obj(sources["feasibility-physical-closure.json"])
    if (
        acceptance.get("schema")
        != "olmo-granite-primary-capacity-feasibility-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_PRIMARY_CAPACITY_FEASIBILITY"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != PINS["predecessor-config.json"]
        or not same(
            acceptance.get("result"), snapshot(sources["feasibility-result.json"])[1]
        )
        or not same(
            acceptance.get("physical_closure"),
            snapshot(sources["feasibility-physical-closure.json"])[1],
        )
        or result.get("schema") != "olmo-granite-primary-capacity-feasibility-result/v1"
        or result.get("config_sha256") != PINS["predecessor-config.json"]
        or result.get("probes") != 4
        or result.get("forward_backward_passes") != 8
        or result.get("optimizer_steps") != 4
        or result.get("endpoints_written") != 0
        or result.get("strict_zero_cleanups") != 4
        or closure.get("schema")
        != "olmo-granite-primary-capacity-feasibility-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_PRIMARY_CAPACITY_FEASIBILITY_PHYSICAL_CLOSURE"
        or closure.get("config_sha256") != PINS["predecessor-config.json"]
        or not same(
            closure.get("result"), snapshot(sources["feasibility-result.json"])[1]
        )
        or closure.get("contains_tensors") is not False
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("tensor_values_loaded") != 0
        or closure.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("accepted feasibility evidence changed")
    for value in (acceptance, result, closure):
        check_flags(value)
    reviews = (
        obj(sources["proposal-review.json"]),
        obj(sources["serialization-bound-review.json"]),
        obj(sources["adapter-review.json"]),
    )
    for review in reviews:
        check_flags(review)
        if review.get("approved") is not True:
            raise ValueError("required review absent")
    if (
        not same(reviews[0].get("proposal"), snapshot(sources["proposal.md"])[1])
        or not same(
            reviews[1].get("amendment"),
            snapshot(sources["serialization-bound-amendment.md"])[1],
        )
        or not same(
            reviews[2].get("files", {}).get("primary_capacity_adapter.py"),
            snapshot(sources["primary_capacity_adapter.py"])[1],
        )
    ):
        raise ValueError("review lineage changed")
    for name in BASE_HELPERS:
        if not same(
            predecessor["helpers"].get(name),
            snapshot(sources[f"helper-{name}.py"])[1],
        ):
            raise ValueError("accepted helper changed: " + name)
    review = obj(sources["code-review-v1.json"])
    check_flags(review)
    if (
        review.get("schema")
        != "olmo-granite-primary-capacity-paired-training-code-review/v1"
        or review.get("verdict")
        != "APPROVE_FIXED_PRIMARY_CAPACITY_PAIRED_TRAINING_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
        or not same(
            review.get("feasibility_acceptance"),
            snapshot(sources["feasibility-acceptance.json"])[1],
        )
        or not same(
            review.get("feasibility_result"),
            snapshot(sources["feasibility-result.json"])[1],
        )
        or not same(
            review.get("feasibility_physical_closure"),
            snapshot(sources["feasibility-physical-closure.json"])[1],
        )
    ):
        raise ValueError("exact code review absent")
    for name in REVIEWED:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("reviewed code changed: " + name)
    return {
        "predecessor": predecessor,
        "payloads": {name: snapshot(path)[0] for name, path in sources.items()},
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    predecessor = resolved["predecessor"]
    payloads = resolved["payloads"]
    files = {
        name: payloads[name]
        for name in (
            "predecessor-config.json",
            "feasibility-acceptance.json",
            "feasibility-result.json",
            "feasibility-physical-closure.json",
            "code-review-v1.json",
            *PRODUCTION,
        )
    }

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    config = {
        "schema": "olmo-granite-primary-capacity-paired-training-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "predecessor_config": staged("predecessor-config.json"),
        "feasibility_acceptance": staged("feasibility-acceptance.json"),
        "feasibility_result": staged("feasibility-result.json"),
        "feasibility_physical_closure": staged("feasibility-physical-closure.json"),
        "proposal": predecessor["proposal"],
        "proposal_review": predecessor["proposal_review"],
        "serialization_bound_amendment": predecessor["serialization_bound_amendment"],
        "serialization_bound_review": predecessor["serialization_bound_review"],
        "serialization_sources": {
            "serialization": {
                "path": "/usr/lib/python3/dist-packages/torch/serialization.py",
                "bytes": 84598,
                "sha256": "8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0",
            },
            "tensor": {
                "path": "/usr/lib/python3/dist-packages/torch/_tensor.py",
                "bytes": 72403,
                "sha256": "e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0",
            },
            "serialization_config": {
                "path": "/usr/lib/python3/dist-packages/torch/utils/serialization/config.py",
                "bytes": 658,
                "sha256": "62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed",
            },
            "inline_container": {
                "path": "/usr/lib/python3/dist-packages/torch/include/caffe2/serialize/inline_container.h",
                "bytes": 10350,
                "sha256": "98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87",
            },
        },
        "primary_capacity_adapter": predecessor["primary_capacity_adapter"],
        "adapter_review": predecessor["adapter_review"],
        "helpers": predecessor["helpers"],
        "code": {key: staged(name) for key, name in CODE.items()},
        "cuda": predecessor["cuda"],
        "lock": predecessor["lock"],
        "models": predecessor["models"],
        "dimensions": predecessor["dimensions"],
        "optimizer": predecessor["optimizer"],
        "training": {
            "arms": ["fixed_primary_control", "independent_rank64_treatment"],
            "updates_per_arm": 2048,
            "total_updates": 4096,
            "epochs_per_arm": 1,
            "cases": 2048,
            "objective": "pure_kl",
            "scored_tokens": 64,
            "schedule_sha256": "ce32552aab226eefc733deb8a7cb81f38b7d2f559c9760b54fbe4d7930292b65",
            "fresh_optimizer_each_arm": True,
        },
        "tensor_budget": {
            "historical_tensor_files": 2050,
            "new_tensor_files": 2,
            "control_endpoint_serialized_bytes_maximum": 819_085_632,
            "treatment_endpoint_serialized_bytes_maximum": 1_007_829_312,
            "pair_endpoint_serialized_bytes_maximum": 1_826_914_944,
            "metadata_bytes_maximum": 512 << 20,
            "disk_reserve_bytes": 30 << 30,
            "minimum_free_bytes": 34_039_169_664,
        },
        "timeout_seconds": 9000,
        "inner_timeout_seconds": 8760,
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "flags": FLAGS,
    }
    return config, files


def write_exclusive(path: Path, raw: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short metadata write")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def build() -> dict[str, Any]:
    outputs = (
        "protocol-h100-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    )
    if any((ROOT / name).exists() for name in outputs):
        raise FileExistsError("immutable build output already exists")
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
        **FLAGS,
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        write_exclusive(stage / name, raw)
    write_exclusive(ROOT / "protocol-h100-v1.json", config_raw)
    write_exclusive(ROOT / "upload-manifest-v1.json", manifest_raw)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as output,
        gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        for name, raw in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            entry.mode = 0o644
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
