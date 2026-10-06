"""Build the reviewed latent-capacity evaluation metadata payload."""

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
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/evaluation-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
BASE = CAMPAIGN / "olmo-granite-two-source-gate-v1/evaluation-v1/protocol-h100-v1.json"
CAPACITY_CONFIG = STUDY / "feasibility-source-contract-v2/protocol-h100-v1.json"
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
ARMS = ("fixed_primary_control", "independent_rank64_treatment")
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
    "compare_capacity.py",
    "test_compare_capacity.py",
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
        / "retrieved-training-host-contract-v2/run-v1/result.json",
        "training-physical-closure.json": TRAIN
        / "training-host-contract-v2-physical-closure-v1.json",
        f"{ARMS[0]}-metadata.json": TRAIN
        / f"retrieved-training-host-contract-v2/run-v1/{ARMS[0]}/adapter-endpoint-{ARMS[0]}-02048.json",
        f"{ARMS[1]}-metadata.json": TRAIN
        / f"retrieved-training-host-contract-v2/run-v1/{ARMS[1]}/adapter-endpoint-{ARMS[1]}-02048.json",
        "seeded-untrained-metadata.json": CAMPAIGN
        / "olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/retrieved-initialization-v1/run-v1/initialization/adapter-seeded-untrained.json",
        "accepted-target-model-manifest.json": TRAIN
        / f"retrieved-training-host-contract-v2/run-v1/{ARMS[0]}/model-before.json",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "comparator.py": ROOT / "compare_capacity.py",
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
    capacity = json.loads(read_bound(CAPACITY_CONFIG)[0])
    review = values["code-review-v1.json"]
    if (
        review.get("schema")
        != "olmo-granite-primary-capacity-evaluation-code-review/v1"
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
        != "ACCEPT_FROZEN_PRIMARY_CAPACITY_DEV64_COHORT"
    ):
        raise ValueError("cohort acceptance changed")
    if (
        values["capture-acceptance.json"].get("verdict")
        != "ACCEPT_VALID_PRIMARY_CAPACITY_SOURCE_CAPTURE"
    ):
        raise ValueError("capture acceptance changed")
    if (
        values["training-acceptance.json"].get("verdict")
        != "ACCEPT_VALID_PRIMARY_CAPACITY_PAIRED_TRAINING_PHASE"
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
        "capacity": capacity,
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    payloads = dict(resolved["payloads"])
    v = resolved["values"]
    base = resolved["base"]
    capacity = resolved["capacity"]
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
                "schema": "olmo-granite-primary-capacity-evaluation-checkpoint-stat-anchors/v1",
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
    helpers.pop("exact_zero_gate", None)
    helpers["primary_capacity_adapter"] = capacity["helpers"][
        "primary_capacity_adapter"
    ]
    config = {
        "schema": "olmo-granite-primary-capacity-evaluation-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": helpers,
        "fresh_dev_cases": staged("data.json"),
        "fresh_dev_acceptance": staged("data-acceptance.json"),
        "capture_acceptance": staged("capture-acceptance.json"),
        "capture_result": staged("capture-result.json"),
        "capture_physical_closure": staged("capture-physical-closure.json"),
        "source_manifest": staged("source-manifest.json"),
        "training_acceptance": staged("training-acceptance.json"),
        "training_result": staged("training-result.json"),
        "training_physical_closure": staged("training-physical-closure.json"),
        f"{ARMS[0]}_endpoint_02048_checkpoint": endpoints[0],
        f"{ARMS[0]}_endpoint_02048_metadata": staged(f"{ARMS[0]}-metadata.json"),
        f"{ARMS[1]}_endpoint_02048_checkpoint": endpoints[1],
        f"{ARMS[1]}_endpoint_02048_metadata": staged(f"{ARMS[1]}-metadata.json"),
        "seeded_untrained_checkpoint": base["seeded_untrained_checkpoint"],
        "seeded_untrained_metadata": staged("seeded-untrained-metadata.json"),
        "accepted_target_model_manifest": staged("accepted-target-model-manifest.json"),
        "checkpoint_stat_identities": staged("checkpoint-stat-identities.json"),
        "comparator": staged("comparator.py"),
        "manifest": base["manifest"],
        "proposal": staged("proposal.md"),
        "proposal_review": staged("proposal-review.json"),
        "code": {k: staged(n) for k, n in CODE.items()},
        "cuda": capacity["cuda"],
        "lock": base["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "models": base["models"],
        "dimensions": {
            "source_layers": 32,
            "source_width": 8192,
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
        "protocol-h100-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    )
    if any((ROOT / n).exists() for n in outputs):
        raise FileExistsError("immutable build output exists")
    config, files = protocol(inputs())
    raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    files["protocol-h100-v1.json"] = raw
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
    write_exclusive(ROOT / "protocol-h100-v1.json", raw)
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
        "config": binding(raw, ROOT / "protocol-h100-v1.json"),
        "manifest": binding(mr, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
