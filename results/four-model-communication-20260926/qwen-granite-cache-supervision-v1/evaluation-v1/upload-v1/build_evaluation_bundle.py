"""Build the reviewed cache-supervision evaluation metadata payload."""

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
    "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/evaluation-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
BASE = (
    CAMPAIGN
    / "qwen-granite-matched-fresh-coverage-v1/evaluation-v1/protocol-gh200-v1.json"
)
TRAIN = STUDY / "training-v1"
CAPTURE = STUDY / "capture-v1"
COHORT = STUDY / "cohort-v1"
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
ARMS = ("pure_kl_control", "kl_cache_0p02_treatment")
CODE = {
    "driver": "evaluate_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
}
PRODUCTION = (*CODE.values(), "build_evaluation_bundle.py", "operate_evaluation.py")
REVIEWED = PRODUCTION + (
    "test_evaluate_phase.py",
    "test_collect_evaluation.py",
    "test_collect_evaluation_integration.py",
    "test_build_evaluation_bundle.py",
    "test_operate_evaluation.py",
    "test_launch_evaluation.py",
    "compare_cache_supervision.py",
    "test_compare_cache_supervision.py",
)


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
        chunks = []
        while chunk := os.read(fd, 8 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(fd)
        current = path.lstat()

        def ident(x: os.stat_result) -> tuple[int, int, int, int]:
            return (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns)

        if (
            ident(before) != ident(after)
            or ident(after) != ident(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("file changed during read")
        return raw, binding(raw, path.absolute())
    finally:
        os.close(fd)


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and a.get("bytes") == b.get("bytes")
        and a.get("sha256") == b.get("sha256")
    )


def false_flags(v: Mapping[str, Any], label: str) -> None:
    if any(v.get(k) is not x for k, x in FLAGS.items()):
        raise ValueError(label + " flags changed")


def file_sources() -> dict[str, Path]:
    return {
        "data.json": COHORT / "data-v1/cases-v1.json",
        "data-acceptance.json": COHORT / "cohort-independent-acceptance-v1.json",
        "capture-acceptance.json": CAPTURE / "capture-independent-acceptance-v1.json",
        "capture-result.json": CAPTURE / "retrieved-capture-v1/run-v1/result.json",
        "capture-physical-closure.json": CAPTURE / "capture-physical-closure-v1.json",
        "source-manifest.json": CAPTURE
        / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "training-acceptance.json": TRAIN / "training-independent-acceptance-v1.json",
        "training-result.json": TRAIN
        / "retrieved-paired-training-v1/run-v1/result.json",
        "training-physical-closure.json": TRAIN
        / "paired-training-physical-closure-v1.json",
        f"{ARMS[0]}-metadata.json": TRAIN
        / f"retrieved-paired-training-v1/run-v1/{ARMS[0]}/adapter-endpoint-{ARMS[0]}-03456.json",
        f"{ARMS[1]}-metadata.json": TRAIN
        / f"retrieved-paired-training-v1/run-v1/{ARMS[1]}/adapter-endpoint-{ARMS[1]}-03456.json",
        "seeded-untrained-metadata.json": CAMPAIGN
        / "qwen-granite-coverage-960-v1/training-v1/upload-v1/seeded-control-metadata.json",
        "accepted-target-model-manifest.json": TRAIN
        / f"retrieved-paired-training-v1/run-v1/{ARMS[0]}/model-before.json",
        "runtime-serialization-amendment.json": TRAIN
        / "runtime-serialization-amendment-v1.json",
        "runtime-serialization-review.json": TRAIN
        / "runtime-serialization-independent-review-v1.json",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "comparator.py": ROOT / "compare_cache_supervision.py",
        "code-review-v1.json": ROOT / "evaluation-code-review-v1.json",
        **{name: ROOT / name for name in PRODUCTION},
    }


def inputs() -> dict[str, Any]:
    sources = file_sources()
    snaps = {name: read_bound(path) for name, path in sources.items()}
    values = {
        name: json.loads(raw)
        for name, (raw, _) in snaps.items()
        if name.endswith(".json")
    }
    base = json.loads(read_bound(BASE)[0])
    review = values["code-review-v1.json"]
    if (
        review.get("schema")
        != "qwen-granite-cache-supervision-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_CACHE_SUPERVISION_EVALUATION_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
    ):
        raise ValueError("evaluation code review changed")
    false_flags(review, "code review")
    for name in REVIEWED:
        if not same(review["files"][name], read_bound(ROOT / name)[1]):
            raise ValueError("reviewed file changed: " + name)
    if (
        values["data-acceptance.json"].get("verdict")
        != "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT"
    ):
        raise ValueError("cohort acceptance changed")
    if (
        values["capture-acceptance.json"].get("verdict")
        != "ACCEPT_VALID_CACHE_SUPERVISION_SOURCE_CAPTURE"
    ):
        raise ValueError("capture acceptance changed")
    if (
        values["training-acceptance.json"].get("verdict")
        != "ACCEPT_VALID_CACHE_SUPERVISION_PAIRED_TRAINING_PHASE"
    ):
        raise ValueError("training acceptance changed")
    for name, value in values.items():
        if isinstance(value, Mapping) and any(k in value for k in FLAGS):
            false_flags(value, name)
    if not same(
        base["seeded_untrained_metadata"], snaps["seeded-untrained-metadata.json"][1]
    ) or not same(
        base["accepted_target_model_manifest"],
        snaps["accepted-target-model-manifest.json"][1],
    ):
        raise ValueError("accepted model metadata changed")
    return {
        "payloads": {n: r for n, (r, _) in snaps.items()},
        "values": values,
        "base": base,
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    payloads = dict(resolved["payloads"])
    v = resolved["values"]
    base = resolved["base"]
    physical = v["training-physical-closure.json"]
    metas = [v[f"{a}-metadata.json"] for a in ARMS]
    model_binding = binding(
        payloads["accepted-target-model-manifest.json"],
        Path("accepted-target-model-manifest.json"),
    )
    model_rows = [
        physical.get("files", {}).get(f"run-v1/{arm}/model-before.json") for arm in ARMS
    ]
    if any(not same(model_binding, row) for row in model_rows):
        raise ValueError("accepted target model manifests diverged")
    endpoints = [m["checkpoint"] for m in metas]
    endpoint_stats = physical["endpoint_stats"]
    stats = []
    for arm, endpoint in zip(ARMS, endpoints, strict=True):
        row = endpoint_stats[arm]
        if row["path"] != endpoint["path"] or row["bytes"] != endpoint["bytes"]:
            raise ValueError("endpoint physical stat changed")
        stats.append(row)
    seed_stat = physical.get("seeded_control_checkpoint_stat")
    seed_path = base["seeded_untrained_checkpoint"]["path"]
    if (
        not isinstance(seed_stat, Mapping)
        or seed_stat.get("path") != seed_path
        or seed_stat.get("bytes") != base["seeded_untrained_checkpoint"]["bytes"]
    ):
        raise ValueError("accepted seeded checkpoint stat changed")
    stats.append(seed_stat)
    stat_raw = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-evaluation-checkpoint-stat-anchors/v1",
                "training_physical_closure_sha256": hashlib.sha256(
                    payloads["training-physical-closure.json"]
                ).hexdigest(),
                "historical_files_hashed": 0,
                "files": stats,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    payloads["checkpoint-stat-identities.json"] = stat_raw
    files = dict(payloads)

    def staged(name: str):
        return binding(files[name], REMOTE / name)

    helpers = dict(base["helpers"])
    config = {
        "schema": "qwen-granite-cache-supervision-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helpers,
        "data": staged("data.json"),
        "data_acceptance": staged("data-acceptance.json"),
        "capture_acceptance": staged("capture-acceptance.json"),
        "capture_result": staged("capture-result.json"),
        "capture_physical_closure": staged("capture-physical-closure.json"),
        "source_manifest": staged("source-manifest.json"),
        "training_acceptance": staged("training-acceptance.json"),
        "training_result": staged("training-result.json"),
        "training_physical_closure": staged("training-physical-closure.json"),
        f"{ARMS[0]}_endpoint_03456_checkpoint": endpoints[0],
        f"{ARMS[0]}_endpoint_03456_metadata": staged(f"{ARMS[0]}-metadata.json"),
        f"{ARMS[1]}_endpoint_03456_checkpoint": endpoints[1],
        f"{ARMS[1]}_endpoint_03456_metadata": staged(f"{ARMS[1]}-metadata.json"),
        "seeded_untrained_checkpoint": base["seeded_untrained_checkpoint"],
        "seeded_untrained_metadata": staged("seeded-untrained-metadata.json"),
        "accepted_target_model_manifest": staged("accepted-target-model-manifest.json"),
        "checkpoint_stat_identities": staged("checkpoint-stat-identities.json"),
        "comparator": staged("comparator.py"),
        "manifest": base["manifest"],
        "proposal": staged("proposal.md"),
        "proposal_review": staged("proposal-review.json"),
        "runtime_serialization_amendment": staged(
            "runtime-serialization-amendment.json"
        ),
        "runtime_serialization_review": staged("runtime-serialization-review.json"),
        "code": {k: staged(n) for k, n in CODE.items()},
        "cuda": base["cuda"],
        "lock": base["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "models": base["models"],
        "dimensions": {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 40,
            "target_width": 2048,
            "rank": 256,
            "residual_rank": 64,
        },
        "parity": base["parity"],
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": FLAGS,
    }
    return config, files


def write_exclusive(path: Path, raw: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(raw)
        while view:
            n = os.write(fd, view)
            if n <= 0:
                raise OSError("short write")
            view = view[n:]
        os.fsync(fd)
    finally:
        os.close(fd)


def build() -> dict[str, Any]:
    outputs = (
        "protocol-gh200-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    )
    if any((ROOT / n).exists() for n in outputs):
        raise FileExistsError("immutable build output exists")
    config, files = protocol(inputs())
    raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    files["protocol-gh200-v1.json"] = raw
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {n: binding(v, REMOTE / n) for n, v in sorted(files.items())},
        **FLAGS,
    }
    mr = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for n, v in files.items():
        write_exclusive(stage / n, v)
    write_exclusive(ROOT / "protocol-gh200-v1.json", raw)
    write_exclusive(ROOT / "upload-manifest-v1.json", mr)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for n, v in sorted(files.items()):
            info = tarfile.TarInfo(n)
            info.size = len(v)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(v))
    return {
        "config": binding(raw, ROOT / "protocol-gh200-v1.json"),
        "manifest": binding(mr, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
