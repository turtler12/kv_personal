"""Build the metadata-only cache-supervision feasibility payload."""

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
TRAINING = (
    CAMPAIGN / "qwen-granite-matched-fresh-coverage-v1/training-budget-contract-v1"
)
COHORT = STUDY / "cohort-v1"
V1 = STUDY / "feasibility-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/feasibility-objective-contract-v2"
)
REMOTE = REMOTE_ROOT / "code-v1"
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
HELPERS = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_runtime",
    "selected_layer_training",
    "train_core",
    "fit_probe",
)
PROBES = [
    {
        "case_id": case,
        "training_step": step,
        "source_tokens": source,
        "target_tokens": target,
        "extreme": extreme,
        "arm": arm,
    }
    for case, step, source, target, extreme in (
        ("wikitext-train-176889d861c9352c1cf48e80", 740, 646, 696, "maximum_source"),
        ("wikitext-train-b82eebb180a4fa0f2ddfd4b0", 645, 629, 720, "maximum_target"),
    )
    for arm in ("kl_cache_0p02_treatment",)
]
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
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


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".md", ".jsonl"}:
        raise ValueError("metadata/code only")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular file required")
        chunks = []
        while chunk := os.read(fd, 8 << 20):
            chunks.append(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    current = path.lstat()

    def identity(v: os.stat_result) -> tuple[int, int, int, int]:
        return v.st_dev, v.st_ino, v.st_size, v.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise ValueError("file changed during snapshot")
    return raw, binding(raw, path.absolute())


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and all(a.get(k) == b.get(k) for k in ("bytes", "sha256"))
    )


def check_flags(v: Mapping[str, Any]) -> None:
    if any(v.get(k) is not False for k in FLAGS):
        raise ValueError("nonqualification flags changed")


def file_sources() -> dict[str, Path]:
    upload = TRAINING / "upload-v1"
    retrieved = TRAINING / "retrieved-training-v1/run-v1"
    helper_root = CAMPAIGN / "qwen-granite-generalization-v1/upload-v1"
    helper_base = CAMPAIGN / "qwen-granite-adapter-fit-v1/upload-v1"
    s = {
        "predecessor-config.json": TRAINING / "protocol-gh200-v1.json",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "fresh-dev-cases.json": COHORT / "data-v1/cases-v1.json",
        "fresh-dev-acceptance.json": COHORT / "cohort-independent-acceptance-v1.json",
        "objective-switch.py": V1 / "objective_switch.py",
        "objective-review.json": ROOT / "objective-code-review-v1.json",
        "matched-fresh-training-acceptance.json": TRAINING
        / "training-independent-acceptance-v1.json",
        "matched-fresh-training-result.json": retrieved / "result.json",
        "matched-fresh-training-physical-closure.json": TRAINING
        / "training-physical-closure-v1.json",
        "fresh-endpoint-metadata.json": retrieved
        / "training/adapter-endpoint-02496.json",
        "seeded-control-metadata.json": upload / "seeded-control-metadata.json",
        "seeded-control-manifest.json": upload / "seeded-control-manifest.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
    }
    for name in PRODUCTION:
        s[name] = ROOT / name
    for name in HELPERS:
        s[f"helper-{name}.py"] = (
            helper_base if name in {"objective_switch", "train_core"} else helper_root
        ) / f"{name}.py"
    s["helper-training_phase.py"] = TRAINING / "training_phase.py"
    s["helper-objective_switch.py"] = ROOT / "objective_switch.py"
    return s


def inputs() -> dict[str, Any]:
    cache = {}

    def snap(path):
        if path not in cache:
            cache[path] = read_bound(path)
        return cache[path]

    def obj(path):
        v = json.loads(snap(path)[0])
        if not isinstance(v, dict):
            raise ValueError("metadata object required")
        return v

    s = file_sources()
    predecessor = obj(s["predecessor-config.json"])
    acceptance = obj(s["matched-fresh-training-acceptance.json"])
    result = obj(s["matched-fresh-training-result.json"])
    physical = obj(s["matched-fresh-training-physical-closure.json"])
    endpoint = obj(s["fresh-endpoint-metadata.json"])
    seeded = obj(s["seeded-control-metadata.json"])
    fresh_cases = obj(s["fresh-dev-cases.json"])
    fresh_acceptance = obj(s["fresh-dev-acceptance.json"])
    for item in (acceptance, result, physical, endpoint, seeded):
        check_flags(item)
    if (
        acceptance.get("approved") is not True
        or not same(
            acceptance.get("result"), snap(s["matched-fresh-training-result.json"])[1]
        )
        or not same(
            acceptance.get("physical_closure"),
            snap(s["matched-fresh-training-physical-closure.json"])[1],
        )
    ):
        raise ValueError("matched-fresh training acceptance changed")
    if (
        result.get("updates") != 960
        or result.get("strict_zero") is not True
        or endpoint.get("label") != "fresh_coverage_endpoint_02496"
        or endpoint.get("step") != 2496
        or not same(endpoint.get("checkpoint"), physical.get("endpoint"))
    ):
        raise ValueError("accepted endpoint lineage changed")
    if physical.get("endpoint_stat", {}).get("path") != physical.get(
        "endpoint", {}
    ).get("path"):
        raise ValueError("accepted endpoint stat changed")
    if (
        fresh_cases.get("schema") != "qwen-granite-cache-supervision-cases/v1"
        or fresh_cases.get("data_selected") is not True
        or fresh_cases.get("selection_performed") is not True
        or fresh_acceptance.get("approved") is not True
        or fresh_acceptance.get("schema")
        != "qwen-granite-cache-supervision-cohort-independent-acceptance/v1"
        or fresh_acceptance.get("verdict") != "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT"
        or fresh_acceptance.get("data") != snap(s["fresh-dev-cases.json"])[1]
        or len(fresh_cases.get("validation_ids", [])) != 64
        or len(fresh_cases.get("validation_cases", [])) != 64
        or any(fresh_cases.get(key) is not False for key in FLAGS)
        or any(fresh_acceptance.get(key) is not False for key in FLAGS)
    ):
        raise ValueError("accepted fresh DEV64 cohort changed")
    for name in ("proposal-review.json",):
        item = obj(s[name])
        check_flags(item)
        if item.get("approved") is not True:
            raise ValueError("required review absent")
    objective_review = obj(s["objective-review.json"])
    check_flags(objective_review)
    if (
        set(objective_review)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "objective",
            "prior_review",
            "files",
            *FLAGS,
        }
        or objective_review.get("schema")
        != "qwen-granite-cache-supervision-objective-code-review/v1"
        or objective_review.get("verdict") != "APPROVE_FIXED_KL_CACHE_0P02_OBJECTIVE"
        or objective_review.get("approved") is not True
        or set(objective_review.get("files", {}))
        != {"objective_switch.py", "test_objective_switch.py"}
        or not same(
            objective_review["files"]["objective_switch.py"],
            snap(V1 / "objective_switch.py")[1],
        )
        or not same(
            objective_review["files"]["test_objective_switch.py"],
            snap(V1 / "test_objective_switch.py")[1],
        )
        or not same(
            objective_review.get("objective"), snap(s["objective-switch.py"])[1]
        )
        or not same(
            objective_review.get("prior_review"),
            snap(V1 / "objective-code-review-v1.json")[1],
        )
    ):
        raise ValueError("exact repaired objective review absent")
    review = obj(s["code-review-v1.json"])
    check_flags(review)
    if review.get("approved") is not True or set(review.get("files", {})) != set(
        REVIEWED
    ):
        raise ValueError("exact code review absent")
    for name in REVIEWED:
        if not same(review["files"][name], snap(ROOT / name)[1]):
            raise ValueError("reviewed code changed: " + name)
    return {
        "predecessor": predecessor,
        "result": result,
        "physical": physical,
        "endpoint": endpoint,
        "seeded": seeded,
        "fresh_cases": fresh_cases,
        "fresh_acceptance": fresh_acceptance,
        "payloads": {name: snap(path)[0] for name, path in s.items()},
    }


def protocol(r: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    predecessor, files = r["predecessor"], dict(r["payloads"])

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    files["fresh-endpoint-manifest.json"] = (
        json.dumps(
            r["endpoint"]["adapter_manifest"], indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    ).encode()
    helpers = {name: staged(f"helper-{name}.py") for name in HELPERS}
    helpers.update(
        training_phase=staged("helper-training_phase.py"),
        objective_switch=staged("helper-objective_switch.py"),
    )
    config = {
        "schema": "qwen-granite-cache-supervision-feasibility-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "predecessor_config": staged("predecessor-config.json"),
        "proposal": staged("proposal.md"),
        "proposal_review": staged("proposal-review.json"),
        "fresh_dev_cases": staged("fresh-dev-cases.json"),
        "fresh_dev_acceptance": staged("fresh-dev-acceptance.json"),
        "matched_fresh_training_acceptance": staged(
            "matched-fresh-training-acceptance.json"
        ),
        "matched_fresh_training_result": staged("matched-fresh-training-result.json"),
        "matched_fresh_training_physical_closure": staged(
            "matched-fresh-training-physical-closure.json"
        ),
        "fresh_endpoint_checkpoint": r["physical"]["endpoint"],
        "fresh_endpoint_metadata": staged("fresh-endpoint-metadata.json"),
        "fresh_endpoint_manifest": staged("fresh-endpoint-manifest.json"),
        "seeded_control_checkpoint": predecessor["seeded_control_checkpoint"],
        "seeded_control_metadata": staged("seeded-control-metadata.json"),
        "seeded_control_manifest": staged("seeded-control-manifest.json"),
        "objective_switch": staged("objective-switch.py"),
        "objective_review": staged("objective-review.json"),
        "helpers": helpers,
        "code": {k: staged(v) for k, v in CODE.items()},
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
            "minimum_free_bytes": predecessor["tensor_budget"]["minimum_free_bytes"],
            "disk_reserve_bytes": 30 << 30,
        },
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "flags": FLAGS,
    }
    return config, files


def build() -> dict[str, Any]:
    if any(
        (ROOT / n).exists()
        for n in (
            "protocol-gh200-v1.json",
            "upload-v1",
            "upload-manifest-v1.json",
            "code-config-data-v1.tar.gz",
        )
    ):
        raise FileExistsError("immutable build output already exists")
    config, files = protocol(inputs())
    config_raw = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    files["protocol-gh200-v1.json"] = config_raw
    if any("/" in n for n in files):
        raise ValueError("flat inventory required")
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {n: binding(raw, REMOTE / n) for n, raw in sorted(files.items())},
        **FLAGS,
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for n, raw in files.items():
        (stage / n).write_bytes(raw)
    (ROOT / "protocol-gh200-v1.json").write_bytes(config_raw)
    (ROOT / "upload-manifest-v1.json").write_bytes(manifest_raw)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        for n, raw in sorted(files.items()):
            entry = tarfile.TarInfo(n)
            entry.size, entry.mode = len(raw), 0o644
            tar.addfile(entry, io.BytesIO(raw))
    return {
        "config": binding(config_raw, ROOT / "protocol-gh200-v1.json"),
        "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
