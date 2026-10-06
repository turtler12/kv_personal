"""Build the metadata-only H100 primary-capacity feasibility payload."""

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
CAMPAIGN = STUDY.parent
PREDECESSOR = CAMPAIGN / "olmo-granite-two-source-gate-v1/feasibility-allocator42-v1"
COMMON = CAMPAIGN / "olmo-granite-selected-layer-comparison-v1/evaluation-v1/upload-v1"
ADAPTER_FIT = CAMPAIGN / "qwen-granite-adapter-fit-v1/upload-v1"
SELECTED = CAMPAIGN / "olmo-granite-selected-layer-comparison-v1"
RECOMPUTE = CAMPAIGN / "olmo-granite-two-source-gate-v1/alpha-zero-recompute-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/feasibility-source-contract-v2"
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
    "driver": "probe_phase.py",
    "launcher": "launch_feasibility.py",
    "collector": "collect_feasibility.py",
}
PRODUCTION = (*CODE.values(), "build_bundle.py", "operate.py")
REVIEWED = PRODUCTION + (
    "test_probe_phase.py",
    "test_collect_feasibility.py",
    "test_build_bundle.py",
    "test_operate.py",
    "test_launch_feasibility.py",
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
PROBES = [
    {
        "case_id": case_id,
        "training_step": step,
        "source_tokens": source,
        "target_tokens": target,
        "extreme": extreme,
        "arm": arm,
    }
    for case_id, step, source, target, extreme in (
        (
            "wikitext-train-c0ab49320a3fd6cb02adf251",
            1692,
            639,
            708,
            "maximum_source",
        ),
        (
            "wikitext-train-c1d3603fa6d805b903aea3f2",
            652,
            607,
            720,
            "maximum_target",
        ),
    )
    for arm in ("fixed_primary_control", "independent_rank64_treatment")
]
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
OPTIMIZER = {
    "name": "AdamW",
    "lr": 1e-5,
    "eps": 1e-6,
    "betas": [0.9, 0.999],
    "weight_decay": 0.01,
    "foreach": False,
    "clip_norm": 1.0,
}
PINS = {
    "predecessor-config.json": "16217c7c50a61d63c9888fa9abefb7424d491cc0c3a4bd7ac4eb28182a96440e",
    "proposal.md": "eb3b9cd85842b8c4334ac2163952356b661fac5049d9dac0d407787e7d8a798c",
    "proposal-review.json": "80c7b838fc50711186ef5782c58b90444be9bbaaf372aff365150e36ed43e012",
    "serialization-bound-amendment.md": "e64cdb9e426f11ae75cb4c1ea0fc76949eb0eb961bf693624321bedf6012754d",
    "serialization-bound-review.json": "d88c791e983fc79acaa62703f9eb0113b9087c5c189bf606c4e02c06c2799b5d",
    "primary_capacity_adapter.py": "194d58adbfecf501f7f3102b940bd2ada5879b5233bf9563b00056b80bc201d3",
    "adapter-review.json": "eba6e292124c76d9320854e193a27ff6cd51f1742fe07af05b8675e61416a6ac",
    "helper-predecessor_phase.py": "29d573d30559669585ed0bc299a1d2f3e149c274bf46ead871859fb481dc10ec",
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
        "predecessor-config.json": PREDECESSOR / "protocol-h100-v1.json",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "serialization-bound-amendment.md": STUDY
        / "adapter-v1/SERIALIZATION-BOUND-AMENDMENT.md",
        "serialization-bound-review.json": STUDY
        / "adapter-v1/serialization-bound-independent-review-v1.json",
        "primary_capacity_adapter.py": STUDY / "adapter-v1/primary_capacity_adapter.py",
        "adapter-review.json": STUDY / "adapter-v1/adapter-code-review-v1.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
        "helper-predecessor_phase.py": PREDECESSOR / "feasibility_phase.py",
        "helper-primary_capacity_adapter.py": STUDY
        / "adapter-v1/primary_capacity_adapter.py",
    }
    for name in PRODUCTION:
        sources[name] = ROOT / name
    for name in BASE_HELPERS:
        if name == "selected_layer_training":
            path = SELECTED / "selected_layer_training.py"
        elif name in {"objective_switch", "train_core"}:
            path = ADAPTER_FIT / f"{name}.py"
        elif name == "exact_zero_gate":
            path = RECOMPUTE / "exact_zero_gate.py"
        else:
            path = COMMON / f"{name}.py"
        sources[f"helper-{name}.py"] = path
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
        != "olmo-granite-two-source-gate-feasibility-allocator42-config/v1"
        or predecessor.get("flags") != FLAGS
    ):
        raise ValueError("accepted predecessor changed")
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
        != "olmo-granite-primary-capacity-feasibility-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_PRIMARY_CAPACITY_FEASIBILITY_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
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
    files = dict(resolved["payloads"])

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    helpers = {name: staged(f"helper-{name}.py") for name in BASE_HELPERS}
    helpers.update(
        predecessor_phase=staged("helper-predecessor_phase.py"),
        primary_capacity_adapter=staged("helper-primary_capacity_adapter.py"),
    )
    config = {
        "schema": "olmo-granite-primary-capacity-feasibility-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "predecessor_config": staged("predecessor-config.json"),
        "proposal": staged("proposal.md"),
        "proposal_review": staged("proposal-review.json"),
        "serialization_bound_amendment": staged("serialization-bound-amendment.md"),
        "serialization_bound_review": staged("serialization-bound-review.json"),
        "primary_capacity_adapter": staged("primary_capacity_adapter.py"),
        "adapter_review": staged("adapter-review.json"),
        "helpers": helpers,
        "code": {key: staged(name) for key, name in CODE.items()},
        "probes": PROBES,
        "cuda": predecessor["cuda"],
        "lock": predecessor["lock"],
        "models": predecessor["models"],
        "dimensions": DIMENSIONS,
        "optimizer": OPTIMIZER,
        "tensor_budget": {
            "historical_tensor_files": 4,
            "new_tensor_files": 0,
            "metadata_bytes_maximum": 256 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "flags": FLAGS,
    }
    return config, files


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
        (stage / name).write_bytes(raw)
    (ROOT / "protocol-h100-v1.json").write_bytes(config_raw)
    (ROOT / "upload-manifest-v1.json").write_bytes(manifest_raw)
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
