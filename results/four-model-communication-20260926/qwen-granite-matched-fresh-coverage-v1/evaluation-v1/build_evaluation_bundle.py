"""Build the reviewed matched-fresh evaluation payload without tensor transport."""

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
    "/home/ubuntu/model-mesh-20260926/qwen-granite-matched-fresh-coverage-v1/evaluation-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
BASE = (
    CAMPAIGN
    / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/protocol-gh200-v1.json"
)
FIT_BASE = (
    CAMPAIGN / "qwen-granite-coverage-960-v1/evaluation-v1/protocol-gh200-v1.json"
)
FIT_BASE_SHA256 = "b57941c96eb71185cb12e1285b6154045de695f693c120e3f4573637ab6308b2"
REPEAT = CAMPAIGN / "qwen-granite-repeat-pass-v1/training-v1"
FRESH = STUDY / "training-budget-contract-v1"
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
PLAN_SHA256 = "a55bd4d7e502d457cc3c2c7d5a01cfad3ca1a4b9d0969af37204ac95f7228901"
PROSPECTIVE_SHA256 = "00db67450e8f04b9fadca7de6d0b1774afa29ff2a1eefa76353a8852d40cdb5e"
CODE = {
    "driver": "evaluate_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
}
REVIEWED = (
    "evaluate_phase.py",
    "test_evaluate_phase.py",
    "collect_evaluation.py",
    "test_collect_evaluation.py",
    "compare_matched_fresh.py",
    "test_compare_matched_fresh.py",
    "build_evaluation_bundle.py",
    "test_build_evaluation_bundle.py",
    "operate_evaluation.py",
    "test_operate_evaluation.py",
    "launch_evaluation.py",
    "test_launch_evaluation.py",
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
        raw = os.read(fd, before.st_size + 1)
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
        return (raw, binding(raw, path.absolute()))
    finally:
        os.close(fd)


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and (a.get("bytes") == b.get("bytes"))
        and (a.get("sha256") == b.get("sha256"))
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " qualification flags changed")


def inputs() -> dict[str, Any]:
    paths = {
        "plan": STUDY / "PLAN.md",
        "prospective_inputs": STUDY / "prospective-inputs-v1.json",
        "plan_approval": STUDY / "prospective-plan-review-v1.json",
        "data": STUDY / "data-v1/cases-v1.json",
        "data_acceptance": STUDY / "data-v1/data-independent-acceptance-v1.json",
        "capture_acceptance": STUDY
        / "capture-v1/capture-independent-acceptance-v1.json",
        "capture_result": STUDY / "capture-v1/retrieved-capture-v1/run-v1/result.json",
        "capture_physical_closure": STUDY
        / "capture-v1/capture-physical-closure-v1.json",
        "source_manifest": STUDY
        / "capture-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "repeat_training_acceptance": REPEAT
        / "training-independent-acceptance-v1.json",
        "repeat_training_result": REPEAT / "retrieved-training-v1/run-v1/result.json",
        "repeat_training_physical_closure": REPEAT
        / "training-physical-closure-v1.json",
        "repeat_pass_endpoint_02496_metadata": REPEAT
        / "retrieved-training-v1/run-v1/training/adapter-endpoint-02496.json",
        "fresh_training_acceptance": FRESH / "training-independent-acceptance-v1.json",
        "fresh_training_result": FRESH / "retrieved-training-v1/run-v1/result.json",
        "fresh_training_physical_closure": FRESH / "training-physical-closure-v1.json",
        "fresh_coverage_endpoint_02496_metadata": FRESH
        / "retrieved-training-v1/run-v1/training/adapter-endpoint-02496.json",
        "endpoint_frozen": FRESH
        / "retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json",
    }
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snap(path: Path):
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    values = {}
    bindings = {}
    for key, path in paths.items():
        raw, b = snap(path)
        bindings[key] = b
        if path.suffix == ".json":
            values[key] = json.loads(raw)
    base_raw, base_binding = snap(BASE)
    base = json.loads(base_raw)
    # The repeat-pass protocol carries train-fit diagnostics, not seed fit lineage.
    # Bind only the original accepted adapter-fit provenance from the coverage base.
    fit_raw, fit_binding = snap(FIT_BASE)
    if fit_binding["sha256"] != FIT_BASE_SHA256:
        raise ValueError("accepted seed fit base changed")
    fit_base = json.loads(fit_raw)
    for key in ("fit_acceptance", "fit_result", "fit_physical_closure"):
        base[key] = fit_base[key]
    review_path = ROOT / "evaluation-code-review-v1.json"
    review_raw, review_binding = snap(review_path)
    review = json.loads(review_raw)
    for name in REVIEWED:
        snap(ROOT / name)
    if (
        review.get("schema")
        != "qwen-granite-matched-fresh-coverage-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_MATCHED_FRESH_EVALUATION_IMPLEMENTATION"
        or review.get("approved") is not True
        or (set(review.get("files", {})) != set(REVIEWED))
    ):
        raise ValueError("evaluation code review changed")
    false_flags(review, "evaluation code review")
    for name in REVIEWED:
        if not same(review["files"][name], snap(ROOT / name)[1]):
            raise ValueError("reviewed file changed: " + name)
    if values["data_acceptance"].get(
        "verdict"
    ) != "ACCEPT_FROZEN_MATCHED_FRESH_COHORT" or not same(
        values["data_acceptance"].get("cases"), bindings["data"]
    ):
        raise ValueError("data acceptance changed")
    prospective = values["prospective_inputs"]
    approval = values["plan_approval"]
    if (
        bindings["plan"]["sha256"] != PLAN_SHA256
        or bindings["prospective_inputs"]["sha256"] != PROSPECTIVE_SHA256
        or prospective.get("schema")
        != "qwen-granite-matched-fresh-coverage-prospective-inputs/v1"
        or approval.get("schema")
        != "qwen-granite-matched-fresh-coverage-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_MATCHED_FRESH_COVERAGE_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), bindings["plan"])
        or not same(approval.get("prospective_inputs"), bindings["prospective_inputs"])
    ):
        raise ValueError("prospective plan acceptance changed")
    false_flags(prospective, "prospective inputs")
    false_flags(approval, "prospective plan approval")
    accepted = prospective.get("accepted_evidence_bindings")
    if not isinstance(accepted, Mapping) or len(accepted) != 45:
        raise ValueError("accepted evidence inventory changed")
    for key, claimed in accepted.items():
        if not isinstance(key, str) or not isinstance(claimed, Mapping):
            raise ValueError("accepted evidence binding changed")
        if set(claimed) != {"path", "bytes", "sha256"}:
            raise ValueError("accepted evidence binding changed: " + key)
        accepted_path = Path(str(claimed["path"]))
        if not accepted_path.is_absolute():
            accepted_path = CAMPAIGN.parent.parent / accepted_path
        if not same(claimed, snap(accepted_path)[1]):
            raise ValueError("accepted evidence changed: " + key)
    false_flags(values["data_acceptance"], "data acceptance")
    for prefix, schema, verdict in (
        (
            "capture",
            "qwen-granite-matched-fresh-coverage-source-capture",
            "ACCEPT_VALID_MATCHED_FRESH_SOURCE_CAPTURE_PHASE",
        ),
        (
            "repeat_training",
            "qwen-granite-repeat-pass-training",
            "ACCEPT_VALID_REPEAT_PASS_TRAINING_PHASE",
        ),
        (
            "fresh_training",
            "qwen-granite-matched-fresh-coverage-training",
            "ACCEPT_VALID_MATCHED_FRESH_COVERAGE_TRAINING_PHASE",
        ),
    ):
        acceptance = values[prefix + "_acceptance"]
        result = values[prefix + "_result"]
        physical = values[prefix + "_physical_closure"]
        if (
            acceptance.get("schema") != schema + "-independent-acceptance/v1"
            or acceptance.get("verdict") != verdict
            or acceptance.get("approved") is not True
            or (not same(acceptance.get("result"), bindings[prefix + "_result"]))
            or (
                not same(
                    acceptance.get("physical_closure"),
                    bindings[prefix + "_physical_closure"],
                )
            )
            or (physical.get("schema") != schema + "-physical-closure/v1")
            or (not same(physical.get("result"), bindings[prefix + "_result"]))
            or (physical.get("strict_zero_cleanup") is not True)
            or (result.get("config_sha256") != acceptance.get("config_sha256"))
        ):
            raise ValueError(prefix + " acceptance changed")
        false_flags(acceptance, prefix + " acceptance")
        false_flags(result, prefix + " result")
        false_flags(physical, prefix + " physical closure")
    for label, prefix in (
        ("repeat_pass_endpoint_02496", "repeat_training"),
        ("fresh_coverage_endpoint_02496", "fresh_training"),
    ):
        if not same(
            values[prefix + "_result"].get("endpoint"), bindings[label + "_metadata"]
        ):
            raise ValueError(label + " metadata changed")
    return {
        "paths": paths,
        "values": values,
        "bindings": bindings,
        "base": base,
        "base_binding": base_binding,
        "fit_base_binding": fit_binding,
        "review": review,
        "review_binding": review_binding,
        "snapshots": snapshots,
    }


def protocol(
    resolved: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, bytes], dict[str, bytes]]:
    p = resolved["paths"]
    v = resolved["values"]
    snapshots = resolved["snapshots"]
    base = resolved["base"]

    def raw(path: Path) -> bytes:
        return snapshots[path][0]

    def remote_name(key: str) -> str:
        return "PLAN.md" if key == "plan" else key + ".json"

    def bind(key: str) -> dict[str, Any]:
        return binding(raw(p[key]), REMOTE / remote_name(key))

    anchors = {
        "schema": "qwen-granite-matched-fresh-coverage-evaluation-checkpoint-stat-anchors/v1",
        "repeat_training_physical_closure_sha256": resolved["bindings"][
            "repeat_training_physical_closure"
        ]["sha256"],
        "fresh_training_physical_closure_sha256": resolved["bindings"][
            "fresh_training_physical_closure"
        ]["sha256"],
        "fit_physical_closure_sha256": base["fit_physical_closure"]["sha256"],
        "historical_files_hashed": 0,
        "files": [
            v["repeat_training_physical_closure"]["endpoint_stat"],
            v["fresh_training_physical_closure"]["endpoint_stat"],
            v["repeat_training_physical_closure"]["seeded_control_stat"],
        ],
    }
    derived = {
        "checkpoint-stat-identities-v1.json": (
            json.dumps(anchors, indent=2, sort_keys=True) + "\n"
        ).encode()
    }
    sources = {remote_name(k): raw(path) for k, path in p.items()}
    for name in CODE.values():
        sources[name] = raw(ROOT / name)
    sources["compare_matched_fresh.py"] = raw(ROOT / "compare_matched_fresh.py")
    sources["evaluation-code-review-v1.json"] = raw(
        ROOT / "evaluation-code-review-v1.json"
    )
    config = {
        "schema": "qwen-granite-matched-fresh-coverage-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": base["helpers"],
        **{k: bind(k) for k in p if not k.endswith("_metadata")},
        "repeat_pass_endpoint_02496_checkpoint": v[
            "repeat_pass_endpoint_02496_metadata"
        ]["checkpoint"],
        "repeat_pass_endpoint_02496_metadata": bind(
            "repeat_pass_endpoint_02496_metadata"
        ),
        "fresh_coverage_endpoint_02496_checkpoint": v[
            "fresh_coverage_endpoint_02496_metadata"
        ]["checkpoint"],
        "fresh_coverage_endpoint_02496_metadata": bind(
            "fresh_coverage_endpoint_02496_metadata"
        ),
        "seeded_untrained_checkpoint": base["seeded_untrained_checkpoint"],
        "seeded_untrained_metadata": base["seeded_untrained_metadata"],
        "accepted_target_model_manifest": base["accepted_target_model_manifest"],
        "fit_acceptance": base["fit_acceptance"],
        "fit_result": base["fit_result"],
        "fit_physical_closure": base["fit_physical_closure"],
        "checkpoint_stat_identities": binding(
            derived["checkpoint-stat-identities-v1.json"],
            REMOTE / "checkpoint-stat-identities-v1.json",
        ),
        "comparator": binding(
            raw(ROOT / "compare_matched_fresh.py"), REMOTE / "compare_matched_fresh.py"
        ),
        "code": {
            k: binding(raw(ROOT / name), REMOTE / name) for k, name in CODE.items()
        },
        "manifest": base["manifest"],
        "cuda": base["cuda"],
        "lock": base["lock"],
        "models": base["models"],
        "dimensions": base["dimensions"],
        "parity": {
            "kl_maximum": 1e-05,
            "nll_delta_maximum": 0.0001,
            "argmax_matches": 64,
        },
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "flags": FLAGS,
    }
    return (config, sources, derived)


def write(path: Path, value: Any) -> bytes:
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return raw


def build() -> dict[str, Any]:
    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    resolved = inputs()
    config, sources, derived = protocol(resolved)
    config_raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    files = {**sources, **derived, "protocol-gh200-v1.json": config_raw}
    if any(("/" in name for name in files)):
        raise ValueError("flat payload inventory changed")
    if write(ROOT / "protocol-gh200-v1.json", config) != config_raw:
        raise ValueError("config serialization changed")
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, data in files.items():
        (stage / name).write_bytes(data)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {n: binding(data, REMOTE / n) for n, data in sorted(files.items())},
    }
    mraw = write(ROOT / "upload-manifest-v1.json", manifest)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 420
            tar.addfile(info, io.BytesIO(data))
    return {
        "config": binding(config_raw, REMOTE / "protocol-gh200-v1.json"),
        "manifest": binding(mraw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), REMOTE_ROOT / archive.name),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
