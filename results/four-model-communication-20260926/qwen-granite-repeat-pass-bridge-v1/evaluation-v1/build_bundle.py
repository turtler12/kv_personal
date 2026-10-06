"""Build the reviewed metadata-only Qwen bridge evaluation payload."""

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
    "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-bridge-v1/evaluation-v1"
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
    "driver": "evaluate_bridge.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_bridge.py",
}
REVIEWED = tuple(CODE.values()) + (
    "build_bundle.py",
    "operate.py",
    "test_evaluate_bridge.py",
    "test_collect_bridge.py",
    "test_remote_collector_execution.py",
    "test_build_bundle.py",
    "test_operate.py",
    "test_launch_evaluation.py",
)


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        a = os.fstat(fd)
        if not stat.S_ISREG(a.st_mode):
            raise ValueError("regular file required")
        with os.fdopen(fd, "rb", closefd=False) as f:
            raw = f.read()
        b = os.fstat(fd)
        c = path.lstat()

        def ident(s: os.stat_result) -> tuple[int, int, int, int]:
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

        if ident(a) != ident(b) or ident(b) != ident(c) or len(raw) != b.st_size:
            raise ValueError("file changed during snapshot")
        return raw, binding(raw, path.absolute())
    finally:
        os.close(fd)


def same(a, b):
    return (
        isinstance(a, Mapping)
        and isinstance(b, Mapping)
        and all(a.get(k) == b.get(k) for k in ("bytes", "sha256"))
    )


def flags(o):
    if any(o.get(k) is not False for k in FLAGS):
        raise ValueError("flags changed")


def inputs():
    snaps = {}

    def snap(p):
        p = Path(p) if Path(p).is_absolute() else Path.cwd() / p
        if p not in snaps:
            snaps[p] = read_bound(p)
        return snaps[p]

    def obj(p):
        o = json.loads(snap(p)[0])
        if not isinstance(o, dict):
            raise ValueError("metadata object required")
        return o

    plan = STUDY / "PLAN.md"
    prospective_path = STUDY / "prospective-inputs-v1.json"
    approval_path = STUDY / "prospective-plan-review-v1.json"
    prospective = obj(prospective_path)
    approval = obj(approval_path)
    flags(prospective)
    flags(approval)
    if (
        prospective.get("schema")
        != "qwen-granite-repeat-pass-bridge-prospective-inputs/v1"
        or approval.get("approved") is not True
        or approval.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_BRIDGE_PLAN"
        or not same(approval.get("plan"), snap(plan)[1])
        or not same(approval.get("prospective_inputs"), snap(prospective_path)[1])
    ):
        raise ValueError("prospective approval changed")
    evidence = prospective.get("accepted_evidence_bindings")
    if not isinstance(evidence, dict):
        raise ValueError("evidence missing")
    for name, b in evidence.items():
        if not same(b, snap(Path(b["path"]))[1]):
            raise ValueError("accepted evidence changed: " + name)
    base = obj(Path(evidence["repeat_evaluation_config"]["path"]))
    seeded_metadata = (
        CAMPAIGN
        / "qwen-granite-coverage-960-v1/training-v1/upload-v1/seeded-control-metadata.json"
    )
    if not same(base.get("seeded_untrained_metadata"), snap(seeded_metadata)[1]):
        raise ValueError("accepted seeded metadata changed")
    review_path = ROOT / "code-review-v1.json"
    review = obj(review_path)
    flags(review)
    if (
        review.get("schema") != "qwen-granite-repeat-pass-bridge-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_BRIDGE_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
    ):
        raise ValueError("code review missing")
    for n in REVIEWED:
        if not same(review["files"][n], snap(ROOT / n)[1]):
            raise ValueError("reviewed file changed: " + n)
    return {
        "prospective": prospective,
        "evidence": evidence,
        "base": base,
        "raw": lambda p: snap(p)[0],
        "plan": plan,
        "prospective_path": prospective_path,
        "approval_path": approval_path,
        "review_path": review_path,
    }


def protocol(x):
    e = x["evidence"]
    raw = x["raw"]
    files = {n: raw(ROOT / n) for n in REVIEWED}
    files["code-review-v1.json"] = raw(x["review_path"])
    files["PLAN.md"] = raw(x["plan"])
    files["prospective-inputs-v1.json"] = raw(x["prospective_path"])
    files["prospective-plan-review-v1.json"] = raw(x["approval_path"])
    mapping = {
        "accepted_checkpoint_identities": "accepted_checkpoint_identities",
        "accepted_seeded_control_identity": "accepted_seeded_control_metadata",
        "accepted_target_model_manifest": "accepted_model_before",
        "accepted_tensor_inventory": "accepted_tensor_inventory",
        "current_endpoint_00576_metadata": "endpoint_00576_metadata",
        "dev_capture_acceptance": "dev_capture_acceptance",
        "dev_capture_physical_closure": "dev_capture_physical_closure",
        "dev_capture_result": "dev_capture_result",
        "dev_native_references": "dev_native_references_metadata",
        "dev_native_references_frozen": "dev_native_references_frozen",
        "dev_source_manifest": "dev_source_manifest",
        "endpoint_00576_frozen": "endpoint_00576_frozen",
        "endpoint_00576_training_acceptance": "endpoint_00576_training_acceptance",
        "endpoint_00576_training_physical_closure": "endpoint_00576_training_physical_closure",
        "endpoint_00576_training_result": "endpoint_00576_training_result",
        "fresh_dev_acceptance": "fresh_dev_acceptance",
        "fresh_dev_cases": "fresh_dev_cases",
        "repeat_evaluation_acceptance": "repeat_evaluation_acceptance",
        "repeat_evaluation_config": "repeat_evaluation_config",
        "repeat_evaluation_physical_closure": "repeat_evaluation_physical_closure",
        "repeat_evaluation_result": "repeat_evaluation_result",
    }
    for key, ek in mapping.items():
        files[key + ".json"] = raw(Path(e[ek]["path"]))
    seeded_metadata = (
        CAMPAIGN
        / "qwen-granite-coverage-960-v1/training-v1/upload-v1/seeded-control-metadata.json"
    )
    files["seeded_untrained_metadata.json"] = raw(seeded_metadata)

    def b(name):
        return binding(files[name], REMOTE / name)

    base = x["base"]
    p = x["prospective"]
    config = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": base["helpers"],
        "models": base["models"],
        "manifest": base["manifest"],
        "dimensions": base["dimensions"],
        "tensor_budget": {
            "historical_tensor_files": 130,
            "new_tensor_files": 0,
            "disk_reserve_bytes": 30 << 30,
        },
        "parity": base["parity"],
        "cuda": base["cuda"],
        "lock": base["lock"],
        "flags": dict(FLAGS),
        "plan": b("PLAN.md"),
        "plan_approval": b("prospective-plan-review-v1.json"),
        "prospective_inputs": b("prospective-inputs-v1.json"),
        "code": {k: b(v) for k, v in CODE.items()},
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "current_endpoint_00576_checkpoint": p["bridge_candidate"]["checkpoint"],
        "seeded_untrained_checkpoint": p["seeded_control"]["checkpoint"],
    }
    for key in mapping:
        config[key] = b(key + ".json")
    config["seeded_untrained_metadata"] = b("seeded_untrained_metadata.json")
    return config, files


def build():
    for n in (
        "protocol-gh200-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / n).exists():
            raise FileExistsError(n)
    config, files = protocol(inputs())
    cr = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    files["protocol-gh200-v1.json"] = cr
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {n: binding(v, REMOTE / n) for n, v in sorted(files.items())},
    }
    mr = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for n, v in files.items():
        (stage / n).write_bytes(v)
    (ROOT / "protocol-gh200-v1.json").write_bytes(cr)
    (ROOT / "upload-manifest-v1.json").write_bytes(mr)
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
        "config": binding(cr, ROOT / "protocol-gh200-v1.json"),
        "manifest": binding(mr, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
