"""Build the fixed TRAIN FiLM diagnostic using metadata and code only."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
REFERENCE = STUDY / "fresh-dev-evaluation-manifest-repair-v1"
SCREEN = STUDY / "workspace-cleanup-retry-v1"
TRAINING = STUDY / "matched-training-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/film-block-bypass-train-v1"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"
LABEL = "fresh_normalized_depth_endpoint_00960"
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)
SOURCES = {
    "stage1_config": (SCREEN / "protocol-gh200-v1.json", "stage1-config.json"),
    "stage1_acceptance": (
        SCREEN / "screen-independent-acceptance-v1.json",
        "stage1-acceptance.json",
    ),
    "stage1_result": (SCREEN / "result-v1.json", "stage1-result.json"),
    "stage1_physical_closure": (SCREEN / "physical-v1.json", "stage1-physical.json"),
    "stage1_selection": (
        SCREEN / "upload-v1/measurement-selection.json",
        "stage1-selection.json",
    ),
    "training_acceptance": (
        TRAINING / "training-independent-acceptance-v1.json",
        "training-acceptance.json",
    ),
    "training_result": (TRAINING / "training-result-v1.json", "training-result.json"),
    "training_physical_closure": (
        TRAINING / "training-physical-closure-v1.json",
        "training-physical.json",
    ),
    "normalized_metadata": (
        REFERENCE / "upload-v1/fresh-normalized-depth-metadata.json",
        "normalized-metadata.json",
    ),
    "accepted_target_model_manifest": (
        REFERENCE / "upload-v1/accepted-target-model-manifest.json",
        "accepted-target-model.json",
    ),
    "proposal": (REFERENCE / "NEXT-DIAGNOSTIC.md", "proposal.md"),
    "proposal_review": (
        REFERENCE / "next-diagnostic-independent-review-v1.json",
        "proposal-review.json",
    ),
    "reference_evaluator": (REFERENCE / "evaluate_phase.py", "reference_evaluator.py"),
    "film_comparator": (ROOT / "compare_film.py", "compare_film.py"),
    "film_comparator_review": (
        ROOT / "comparator-independent-review-v1.json",
        "comparator-review.json",
    ),
}
CODE = {
    "driver": "diagnose_film.py",
    "launcher": "bounded_launcher.py",
    "collector": "collect_film.py",
}
PINS = {
    "reference_config": "6aa1d7e00dfff8ecdf7572ac1048e85b00a6b82618408fb361065f56c8ec3e90",
    "proposal_review": "8f57db51d56193341ab43dd76c828e583577117623ae8011bed67a501225b543",
    "film_comparator_review": "1316b1627a67c0709873f69a7cb98f78ecea2dd97aa681dc36a36efe0b5eaa84",
    "stage1_selection": "eaba567368f9e483433f78741a4dedbf922afd04afc607e45620b61612dd4eed",
    "stage1_acceptance": "8114d11bc5d03ea200cd80ac855ea62272b7d8a18245198eb48833eac74bef08",
    "training_acceptance": "c4603b00de75ff6eb5fe37bc01b0f77ab2749fbb044b4ebb6f52e0fc0fc5b29a",
    "normalized_metadata": "9bd6fa7f0fb2ec6c079847ef8b6d705c388d806d2d945268681aaa3e8ab0da60",
    "accepted_target_model_manifest": "0129e6f9d75761bc2b893310238ce43d06aa8e346608b517a15ade6b7a6ebcb3",
    "proposal": "bca3f4ff87ec5da82fd7ea96f73cbf5ef68fcc24e261c2ab1bc516eaadadaf70",
    "reference_evaluator": "3d052f78b5e6bafe3871af50ba16da55be6dbac1a69886023152ceb9d5d23461",
}


def read_metadata(path: Path) -> bytes:
    if path.suffix not in {".json", ".py", ".md"}:
        raise ValueError("Only code and metadata can enter this payload")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Regular metadata file required")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(fd)
        current = path.lstat()
    finally:
        os.close(fd)

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise ValueError("Metadata changed during read")
    return raw


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def encode(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def same(record: Any, raw: bytes) -> bool:
    return (
        isinstance(record, Mapping)
        and record.get("bytes") == len(raw)
        and record.get("sha256") == hashlib.sha256(raw).hexdigest()
    )


def snapshot_sources() -> dict[str, bytes]:
    sources = {key: read_metadata(path) for key, (path, _) in SOURCES.items()}
    sources["reference_config"] = read_metadata(REFERENCE / "protocol-gh200-v1.json")
    for role, name in CODE.items():
        sources["code_" + role] = read_metadata(ROOT / name)
    return sources


def build_payload(sources: Mapping[str, bytes]) -> dict[str, Any]:
    required = set(SOURCES) | {"reference_config"} | {"code_" + role for role in CODE}
    if set(sources) != required:
        raise ValueError("Exact code and metadata input inventory required")
    for key, expected in PINS.items():
        if hashlib.sha256(sources[key]).hexdigest() != expected:
            raise ValueError(f"Accepted {key} changed")
    stage1 = json.loads(sources["stage1_acceptance"])
    training = json.loads(sources["training_acceptance"])
    for acceptance, keys in (
        (stage1, ("config", "result", "physical")),
        (training, ("result", "physical_closure")),
    ):
        if acceptance.get("approved") is not True or any(
            acceptance.get(k) is not v for k, v in FLAGS.items()
        ):
            raise ValueError(
                "Accepted prerequisite with false qualification flags required"
            )
        for key in keys:
            prefix = "stage1" if acceptance is stage1 else "training"
            source_key = (
                prefix + "_" + ("physical_closure" if key == "physical" else key)
            )
            if not same(acceptance.get(key), sources[source_key]):
                raise ValueError(
                    "Accepted prerequisite crosslink changed: " + source_key
                )
    proposal_review = json.loads(sources["proposal_review"])
    comparator_review = json.loads(sources["film_comparator_review"])
    for review, role in (
        (proposal_review, "proposal"),
        (comparator_review, "film_comparator"),
    ):
        if (
            review.get("approved") is not True
            or review.get("reviewed_by") != "/root/local_probe_review"
        ):
            raise ValueError("Independent proposal/comparator approval required")
        field = "proposal" if role == "proposal" else "comparator"
        if not same(review.get(field), sources[role]):
            raise ValueError("Review does not bind exact proposed code")
    reference = json.loads(sources["reference_config"])
    selection = json.loads(sources["stage1_selection"])["measurement"]
    physical = json.loads(sources["stage1_physical_closure"])
    if len(selection["cases"]) != 32 or selection["bucket_counts"] != {
        "approximately-256": 16,
        "approximately-512": 16,
    }:
        raise ValueError("Fixed TRAIN case inventory changed")
    if [r["file"]["path"] for r in selection["records"]] != [
        r["path"] for r in physical["measurement_source_stat_identities"]
    ]:
        raise ValueError("TRAIN capture stat identity order changed")
    checkpoint = reference[LABEL + "_checkpoint"]
    endpoint = json.loads(sources["normalized_metadata"])
    training_physical = json.loads(sources["training_physical_closure"])
    anchors = [
        r
        for r in training_physical["endpoint_stat_identities"]
        if r["path"] == checkpoint["path"]
    ]
    if (
        len(anchors) != 1
        or endpoint.get("checkpoint") != checkpoint
        or endpoint.get("checkpoint_stat_identity") != anchors[0]
    ):
        raise ValueError("Accepted normalized endpoint identity changed")
    files = {SOURCES[key][1]: raw for key, raw in sources.items() if key in SOURCES}
    files.update({name: sources["code_" + role] for role, name in CODE.items()})
    files["checkpoint-stat-identity.json"] = encode({"file": anchors[0]})
    config = {
        key: copy.deepcopy(reference[key])
        for key in (
            "helpers",
            "manifest",
            "seed",
            "worker_id",
            "models",
            "dimensions",
            "parity",
            "tensor_budget",
            "cuda",
            "lock",
            "flags",
        )
    }
    config.update(
        {
            "schema": "qwen-granite-film-block-bypass-train-config/v1",
            "timeout_seconds": 600,
            "inner_timeout_seconds": 480,
            "output_root": str(REMOTE_ROOT / "attempt-v1"),
            "normalized_checkpoint": copy.deepcopy(checkpoint),
            "checkpoint_stat_identity": binding(
                files["checkpoint-stat-identity.json"],
                REMOTE_CODE / "checkpoint-stat-identity.json",
            ),
            "code": {
                role: binding(files[name], REMOTE_CODE / name)
                for role, name in CODE.items()
            },
        }
    )
    config.update(
        {
            key: binding(files[name], REMOTE_CODE / name)
            for key, (_, name) in SOURCES.items()
        }
    )
    files["protocol-gh200-v1.json"] = encode(config)
    if any(
        Path(name).name != name or Path(name).suffix not in {".py", ".md", ".json"}
        for name in files
    ):
        raise ValueError("Unexpected payload member")
    return {
        "config": config,
        "files": files,
        "config_binding": binding(
            files["protocol-gh200-v1.json"], REMOTE_CODE / "protocol-gh200-v1.json"
        ),
        "tensor_files": 0,
    }
