"""Build the fixed paired cache-supervision experiment from accepted metadata."""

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
BASE = CAMPAIGN / "qwen-granite-matched-fresh-coverage-v1/training-budget-contract-v1"
FEASIBILITY = STUDY / "feasibility-objective-contract-v2"
CAPTURE = STUDY / "capture-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/training-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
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
CODE = {
    "driver": "training_phase.py",
    "launcher": "bounded_launcher.py",
    "collector": "collect_training.py",
}
PRODUCTION = (*CODE.values(), "operate_training.py", "build_training_bundle.py")
REVIEWED = (*PRODUCTION, *("test_" + name for name in PRODUCTION))
BASE_SHA = "c3a43bfc6810a4d3db35d58ebc003e2470cc29a46026511ad9f9b5f0ae56d2a0"
FEASIBILITY_SHA = "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28"
START_SHA = "b682a83ec6e989abffc7a028f1930fb979fb75b367ce7814894275ff3d04530b"
TRAINING = {
    "updates": 960,
    "epochs": 1,
    "cases": 960,
    "objectives": {
        "pure_kl_control": "pure_kl",
        "kl_cache_0p02_treatment": "kl_cache_0p02_treatment",
    },
    "scored_tokens": 64,
    "prior_updates": 2496,
    "added_updates": 960,
    "cumulative_updates": 3456,
    "optimizer_steps": 960,
    "total_optimizer_steps": 1920,
    "fresh_optimizer": True,
    "optimizer_state_resumed": False,
    "arm_order": ["pure_kl_control", "kl_cache_0p02_treatment"],
    "endpoint_labels": [
        "pure_kl_control_endpoint_03456",
        "kl_cache_0p02_treatment_endpoint_03456",
    ],
}
BUDGET = {
    "endpoint_bytes_maximum": 1 << 30,
    "control_endpoint_serialized_bytes_maximum": 311836992,
    "treatment_endpoint_serialized_bytes_maximum": 311836992,
    "pair_endpoint_serialized_bytes_maximum": 623673984,
    "source_serialized_bytes_maximum": 140397055533,
    "study_serialized_bytes_maximum": 172609310253,
    "minimum_free_bytes": 172609310253,
    "disk_reserve_bytes": 30 << 30,
}
BASE_METADATA = (
    "data",
    "data_acceptance",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_source_manifest",
    "seeded_control_metadata",
    "seeded_control_manifest",
    "prospective_inputs",
    "plan",
    "plan_approval",
)
FRESH_FIELDS = {
    "prior_training_acceptance": "matched_fresh_training_acceptance",
    "prior_training_result": "matched_fresh_training_result",
    "prior_training_physical_closure": "matched_fresh_training_physical_closure",
    "starting_checkpoint_metadata": "fresh_endpoint_metadata",
    "starting_adapter_manifest": "fresh_endpoint_manifest",
    **{
        key: key
        for key in (
            "proposal",
            "proposal_review",
            "objective_switch",
            "objective_review",
        )
    },
}


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def encoded(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".json", ".jsonl", ".py", ".md"}:
        raise ValueError("metadata/code payload only")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata file required")
        chunks = []
        while chunk := os.read(fd, 8 << 20):
            chunks.append(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    current = path.lstat()
    identities = [
        (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in (before, after, current)
    ]
    raw = b"".join(chunks)
    if (
        identities[0] != identities[1]
        or identities[1] != identities[2]
        or len(raw) != after.st_size
    ):
        raise ValueError("metadata changed during snapshot")
    return raw, binding(raw, path.absolute())


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(k) == right.get(k) for k in ("bytes", "sha256"))
    )


def inputs() -> tuple[dict[str, Any], dict[str, bytes]]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snap(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def obj(path: Path) -> dict[str, Any]:
        value = json.loads(snap(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    base = obj(BASE / "protocol-gh200-v1.json")
    feasibility = obj(FEASIBILITY / "protocol-gh200-v1.json")
    if (
        snap(BASE / "protocol-gh200-v1.json")[1]["sha256"] != BASE_SHA
        or snap(FEASIBILITY / "protocol-gh200-v1.json")[1]["sha256"] != FEASIBILITY_SHA
    ):
        raise ValueError("accepted predecessor config changed")
    config = dict(base)
    files: dict[str, bytes] = {}

    def stage(key: str, path: Path, expected: Mapping[str, Any] | None = None) -> None:
        raw, observed = snap(path)
        if expected is not None and not same(observed, expected):
            raise ValueError("accepted metadata changed: " + key)
        name = key + path.suffix
        if name in files:
            raise ValueError("duplicate payload member")
        files[name] = raw
        config[key] = binding(raw, REMOTE / name)

    for key in BASE_METADATA:
        stage(key, BASE / "upload-v1" / Path(base[key]["path"]).name, base[key])
    for key, prior_key in FRESH_FIELDS.items():
        row = feasibility[prior_key]
        stage(key, FEASIBILITY / "upload-v1" / Path(row["path"]).name, row)
    stage(
        "accepted_target_model_manifest",
        BASE / "retrieved-training-v1/run-v1/model-before.json",
    )
    for key, path in {
        "runtime_serialization_amendment": ROOT
        / "runtime-serialization-amendment-v1.json",
        "runtime_serialization_review": ROOT
        / "runtime-serialization-independent-review-v1.json",
        "feasibility_acceptance": FEASIBILITY
        / "feasibility-independent-acceptance-v1.json",
        "feasibility_result": FEASIBILITY
        / "retrieved-feasibility-objective-contract-v2/run-v1/result.json",
        "feasibility_physical_closure": FEASIBILITY
        / "feasibility-objective-contract-v2-physical-closure-v1.json",
        "cache_capture_acceptance": CAPTURE / "capture-independent-acceptance-v1.json",
        "cache_capture_result": CAPTURE / "retrieved-capture-v1/run-v1/result.json",
        "cache_capture_physical_closure": CAPTURE / "capture-physical-closure-v1.json",
    }.items():
        stage(key, path)

    def staged_object(key: str) -> dict[str, Any]:
        return json.loads(files[Path(config[key]["path"]).name])

    for prefix in ("prior_training", "feasibility", "cache_capture"):
        accepted, result, physical = (
            staged_object(prefix + suffix)
            for suffix in ("_acceptance", "_result", "_physical_closure")
        )
        if (
            accepted.get("approved") is not True
            or any(accepted.get(k) is not False for k in FLAGS)
            or not same(accepted.get("result"), config[prefix + "_result"])
            or not same(
                accepted.get("physical_closure"), config[prefix + "_physical_closure"]
            )
        ):
            raise ValueError("independent phase acceptance absent: " + prefix)
        if result.get("config_sha256") != accepted.get("config_sha256") or not same(
            physical.get("result"), config[prefix + "_result"]
        ):
            raise ValueError("accepted phase lineage changed: " + prefix)
    prior_physical = staged_object("prior_training_physical_closure")
    config["starting_checkpoint"] = prior_physical["endpoint"]
    if (
        config["starting_checkpoint"]["sha256"] != START_SHA
        or config["starting_checkpoint"] != feasibility["fresh_endpoint_checkpoint"]
    ):
        raise ValueError("starting checkpoint changed")
    if not same(
        staged_object("prior_training_result")["model_before"],
        config["accepted_target_model_manifest"],
    ):
        raise ValueError("target model manifest changed")
    review = obj(ROOT / "training-code-review-v1.json")
    if (
        review.get("schema")
        != "qwen-granite-cache-supervision-paired-training-code-review/v1"
        or review.get("verdict")
        != "APPROVE_FIXED_PAIRED_CACHE_SUPERVISION_TRAINING_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
        or any(review.get(k) is not False for k in FLAGS)
    ):
        raise ValueError("exact independent code review absent")
    for name in REVIEWED:
        if not same(snap(ROOT / name)[1], review["files"][name]):
            raise ValueError("reviewed code changed: " + name)
    files["training-code-review-v1.json"] = snap(ROOT / "training-code-review-v1.json")[
        0
    ]
    for name in PRODUCTION:
        files[name] = snap(ROOT / name)[0]
    config["code"] = {k: binding(files[n], REMOTE / n) for k, n in CODE.items()}
    helpers = {}
    for name, row in feasibility["helpers"].items():
        if name == "training_phase":
            continue
        raw, observed = snap(FEASIBILITY / "upload-v1" / Path(row["path"]).name)
        if not same(observed, row):
            raise ValueError("accepted helper changed: " + name)
        filename = "helper-" + name + ".py"
        files[filename] = raw
        helpers[name] = binding(raw, REMOTE / filename)
    probe_raw, probe_binding = snap(STUDY / "feasibility-v1/probe_phase.py")
    if (
        probe_binding["sha256"]
        != "0e0fce5fe55cdfc13432516c38caaa35fdfb906195541f3f3ea659c9366c019f"
    ):
        raise ValueError("accepted full forward/backward helper changed")
    files["helper-feasibility_phase.py"] = probe_raw
    helpers["feasibility_phase"] = binding(
        probe_raw, REMOTE / "helper-feasibility_phase.py"
    )
    config["serialization_sources"] = {
        key: {
            "path": "/usr/lib/python3/dist-packages/torch/" + suffix,
            "bytes": size,
            "sha256": digest,
        }
        for key, suffix, size, digest in (
            (
                "serialization",
                "serialization.py",
                84598,
                "8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0",
            ),
            (
                "tensor",
                "_tensor.py",
                72403,
                "e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0",
            ),
            (
                "serialization_config",
                "utils/serialization/config.py",
                658,
                "62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed",
            ),
            (
                "inline_container",
                "include/caffe2/serialize/inline_container.h",
                10350,
                "98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87",
            ),
        )
    }
    config.update(
        schema="qwen-granite-cache-supervision-paired-training-config/v1",
        helpers=helpers,
        training=TRAINING,
        tensor_budget=BUDGET,
        output_root=str(REMOTE_ROOT / "attempt-v1"),
        timeout_seconds=3600,
        inner_timeout_seconds=3480,
        flags=FLAGS,
    )
    return config, files


def build() -> dict[str, Any]:
    if any(
        (ROOT / name).exists()
        for name in (
            "upload-v1",
            "upload-manifest-v1.json",
            "protocol-gh200-v1.json",
            "code-config-data-v1.tar.gz",
        )
    ):
        raise FileExistsError("immutable payload output exists")
    config, files = inputs()
    files["protocol-gh200-v1.json"] = encoded(config)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
        **FLAGS,
    }
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        if Path(name).name != name:
            raise ValueError("flat regular payload required")
        with (stage / name).open("xb") as stream:
            stream.write(raw)
    for name, raw in (
        ("protocol-gh200-v1.json", files["protocol-gh200-v1.json"]),
        ("upload-manifest-v1.json", encoded(manifest)),
    ):
        with (ROOT / name).open("xb") as stream:
            stream.write(raw)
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
        "config": binding(
            files["protocol-gh200-v1.json"], ROOT / "protocol-gh200-v1.json"
        ),
        "manifest": binding(encoded(manifest), ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
