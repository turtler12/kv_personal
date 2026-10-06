"""Freeze and operate one metadata-only cache-error diagnostic on the GH200."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
import types
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
EVALUATION = ROOT.parent / "qwen-granite-direct-map-quality-v1/evaluation-v1"
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-error-decomposition-v1"
E_REMOTE = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/evaluation-v1"
)
TRANSPORT_SHA = "e951bdaebe49b7c3201a8641be9abfbaf04283e8b28057a5ee7c0a8c1996df87"
E_CONFIG_SHA = "a13b1feeefe404136c70011f5438624a05c29ce1fa66831f3e9cd9c37a631393"
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "winner_selected",
        "promotion_allowed",
    ),
    False,
)
CODE = {
    "driver": ("decompose_cache.py", "evaluate_phase.py"),
    "launcher": ("launch_decomposition.py", "launch_evaluation.py"),
    "collector": ("collect_decomposition.py", "collect_decomposition.py"),
    "metrics": ("cache_error_metrics.py", "cache_error_metrics.py"),
}
DOCUMENTS = {
    "proposal": ("PROPOSAL.md", "proposal.md"),
    "proposal_review": ("proposal-independent-review-v1.json", "proposal-review.json"),
    "resource_projection": ("resource-projection-v1.json", "resource-projection.json"),
    "resource_projection_review": (
        "resource-projection-independent-review-v1.json",
        "resource-projection-review.json",
    ),
}
ACCEPTED = {
    "acceptance": (
        "evaluation-independent-acceptance-v1.json",
        "evaluation-acceptance.json",
        "cf15aafed5e8600c45c33c490f2cfcbe51ab87517590956d9b16f19f763c83c4",
    ),
    "physical_closure": (
        "evaluation-physical-closure-v1.json",
        "evaluation-physical-closure.json",
        "43de5c37bf03ef8bfd9eb81734603492cfcd21de78f59863b3c0a5cb572f6808",
    ),
    "comparison": (
        "comparison-v1.json",
        "comparison.json",
        "84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e",
    ),
    "comparison_review": (
        "comparison-independent-review-v1.json",
        "comparison-review.json",
        "4965aad872f18d9b3fe77c4d17fdccaf057900eadd0cf7ecd99a3b67bafc1cd9",
    ),
}


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def binding(raw: bytes, path: str | Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def same_content(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return a.get("sha256") == b.get("sha256") and a.get("bytes") == b.get("bytes")


def transport() -> Any:
    # This accepted source supplies only its same-FD metadata reader, transport,
    # and exact-manifest installer. Its experiment-specific dispatcher is unused.
    import os
    import stat

    path = EVALUATION / "operate_evaluation.py"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)

        def identity(s: Any) -> tuple[int, int, int, int]:
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

        if (
            not stat.S_ISREG(before.st_mode)
            or identity(before) != identity(after)
            or identity(after) != identity(path.lstat())
            or hashlib.sha256(raw).hexdigest() != TRANSPORT_SHA
        ):
            raise ValueError("accepted transport identity changed")
    finally:
        os.close(fd)
    module = types.ModuleType("accepted_decomposition_transport")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def prepare(
    snapshots: Any, root: Path = ROOT, evaluation: Path = EVALUATION
) -> tuple[dict[str, bytes], dict[str, Any]]:
    payload: dict[str, bytes] = {}
    review_raw, _ = snapshots.get(root / "code-independent-review-v1.json")
    review = json.loads(review_raw)
    names = {pair[0] for pair in CODE.values()} | {"operate_decomposition.py"}
    if (
        review.get("approved") is not True
        or review.get("schema")
        != "qwen-granite-cache-error-decomposition-code-review/v1"
        or set(review.get("files", {})) != names
        or any(review.get(k) is not v for k, v in FLAGS.items())
    ):
        raise ValueError("exact approved diagnostic code review is absent")
    for name in names:
        _, current = snapshots.get(root / name)
        if current != review["files"][name]:
            raise ValueError("unreviewed diagnostic code: " + name)
    e_raw, _ = snapshots.get(evaluation / "protocol-gh200-v1.json")
    if hashlib.sha256(e_raw).hexdigest() != E_CONFIG_SHA:
        raise ValueError("accepted evaluation config changed")
    e = json.loads(e_raw)
    config: dict[str, Any] = {
        "schema": "qwen-granite-cache-error-decomposition-config/v1",
        "worker_id": "gh200",
        "seed": e["seed"],
        "reference_evaluation_driver": e["code"]["driver"],
        "accepted_evaluation": {
            "config": binding(e_raw, E_REMOTE + "/code-v1/protocol-gh200-v1.json")
        },
        "code": {},
        "cuda": e["cuda"],
        "lock": e["lock"],
        "output_root": REMOTE + "/attempt-v1",
        "timeout_seconds": e["timeout_seconds"],
        "inner_timeout_seconds": e["inner_timeout_seconds"],
        "flags": FLAGS,
    }
    for role, (local, staged) in {**CODE, **DOCUMENTS}.items():
        raw, _ = snapshots.get(root / local)
        payload[staged] = raw
        record = binding(raw, REMOTE + "/code-v1/" + staged)
        if role in CODE:
            config["code"][role] = record
        else:
            config[role] = record
    for role, (local, staged, expected) in ACCEPTED.items():
        raw, _ = snapshots.get(evaluation / local)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("accepted metadata changed: " + local)
        payload[staged] = raw
        config["accepted_evaluation"][role] = binding(
            raw, REMOTE + "/code-v1/" + staged
        )
    proposal_review = json.loads(payload["proposal-review.json"])
    projection_review = json.loads(payload["resource-projection-review.json"])
    projection = json.loads(payload["resource-projection.json"])
    if proposal_review.get("approved") is not True or not same_content(
        proposal_review.get("proposal", {}), config["proposal"]
    ):
        raise ValueError("proposal review changed")
    if projection_review.get("approved") is not True or not same_content(
        projection_review.get("projection", {}), config["resource_projection"]
    ):
        raise ValueError("projection review changed")
    if (
        projection.get("cases") != 64
        or projection.get("metric_rows") != 10240
        or projection.get("historical_tensor_files_hashed") != 0
        or projection.get("tensor_files_created") != 0
        or projection.get("caps")
        != {
            k: e["cuda"][k]
            for k in (
                "allocator_limit_bytes",
                "process_ceiling_bytes",
                "process_rss_ceiling_bytes",
                "disk_reserve_bytes",
            )
        }
        | {"outer_timeout_seconds": 600, "inner_timeout_seconds": 480}
    ):
        raise ValueError("reviewed resource projection changed")
    payload["code-independent-review-v1.json"] = review_raw
    payload["protocol-gh200-v1.json"] = canonical(config)
    if len(payload) != 14 or any(
        Path(n).suffix not in {".json", ".py", ".md"} or "/" in n for n in payload
    ):
        raise ValueError("metadata-only payload inventory changed")
    snapshots.revalidate()
    return payload, config


def freeze(root: Path = ROOT) -> dict[str, Any]:
    helper = transport()
    snapshots = helper.Snapshots()
    payload, _ = prepare(snapshots, root)
    archive_buffer = io.BytesIO()
    with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
        for name, raw in sorted(payload.items()):
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o600
            archive.addfile(member, io.BytesIO(raw))
    archive_raw = archive_buffer.getvalue()
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": REMOTE + "/code-v1",
        "contains_tensors": False,
        "files": {
            n: binding(raw, REMOTE + "/code-v1/" + n)
            for n, raw in sorted(payload.items())
        },
        **FLAGS,
    }
    manifest_raw = canonical(manifest)
    destination = root / "upload-v1"
    snapshots.revalidate()
    destination.mkdir(exist_ok=False)
    for name, raw in payload.items():
        with (destination / name).open("xb") as stream:
            stream.write(raw)
    outputs = {
        "code-config-data-v1.tar.gz": archive_raw,
        "upload-manifest-v1.json": manifest_raw,
        "protocol-gh200-v1.json": payload["protocol-gh200-v1.json"],
    }
    for name, raw in outputs.items():
        with (root / name).open("xb") as stream:
            stream.write(raw)
    bundle = {
        "schema": "qwen-granite-cache-error-decomposition-bundle/v1",
        "config": binding(
            outputs["protocol-gh200-v1.json"], root / "protocol-gh200-v1.json"
        ),
        "archive": binding(archive_raw, root / "code-config-data-v1.tar.gz"),
        "manifest": binding(manifest_raw, root / "upload-manifest-v1.json"),
        "files": 14,
        "tensor_files": 0,
        **FLAGS,
    }
    with (root / "bundle-v1.json").open("xb") as stream:
        stream.write(canonical(bundle))
    return bundle


def load_bundle(helper: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    snapshots = helper.Snapshots()
    payload, config = prepare(snapshots)
    bundle = json.loads(snapshots.get(ROOT / "bundle-v1.json")[0])
    for role, name in (
        ("config", "protocol-gh200-v1.json"),
        ("archive", "code-config-data-v1.tar.gz"),
        ("manifest", "upload-manifest-v1.json"),
    ):
        raw, record = snapshots.get(ROOT / name)
        if record != bundle[role]:
            raise ValueError("frozen bundle binding changed: " + role)
        if role == "config" and raw != payload[name]:
            raise ValueError("frozen config changed")
    manifest = json.loads(snapshots.get(ROOT / "upload-manifest-v1.json")[0])
    if manifest["files"] != {
        n: binding(raw, REMOTE + "/code-v1/" + n) for n, raw in payload.items()
    }:
        raise ValueError("frozen manifest changed")
    return snapshots, bundle, config


def capacity_script(helper: Any) -> str:
    needle = "p['tensor_budget']['native_reference_bytes_maximum']"
    if helper.CAPACITY.count(needle) != 1:
        raise ValueError("accepted capacity template changed")
    # Metadata upper bound is supplied as a literal from the verified projection.
    return helper.CAPACITY.replace(needle, "int(sys.argv[3])")


RUN_BOUND = """import os,pathlib,hashlib,stat,sys
p=pathlib.Path(sys.argv[1]);expected=sys.argv[2];args=sys.argv[3:]
fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
try:
 before=os.fstat(fd)
 with os.fdopen(fd,'rb',closefd=False) as f:raw=f.read()
 after=os.fstat(fd);current=p.lstat()
 identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
 assert stat.S_ISREG(before.st_mode) and identity(before)==identity(after)==identity(current)
 assert hashlib.sha256(raw).hexdigest()==expected
finally:os.close(fd)
sys.argv=[str(p),*args]
exec(compile(raw,str(p),'exec'),{'__name__':'__main__','__file__':str(p)})
"""


def operate(stage: str) -> dict[str, Any]:
    helper = transport()
    snapshots, bundle, config = load_bundle(helper)
    config_path = REMOTE + "/code-v1/protocol-gh200-v1.json"
    config_sha = bundle["config"]["sha256"]
    if stage not in {"upload", "validate", "capacity", "run"}:
        raise ValueError("unsupported operation")
    receipt_path = ROOT / ("root-" + stage + "-v1.json")
    claim = ROOT / (stage + "-v1.claim")
    prerequisites = {
        "upload": (),
        "validate": ("upload",),
        "capacity": ("validate",),
        "run": ("validate", "capacity"),
    }[stage]
    previous = {}
    for prerequisite in prerequisites:
        record = json.loads(
            snapshots.get(ROOT / ("root-" + prerequisite + "-v1.json"))[0]
        )
        if (
            record.get("success") is not True
            or record.get("config_sha256") != config_sha
        ):
            raise ValueError("successful prerequisite absent: " + prerequisite)
        previous[prerequisite] = record
    if stage == "run":
        capacity = previous["capacity"]["result"]
        if (
            not 0 <= time.time() - capacity["observed_unix"] <= 300
            or capacity["lock_free"] is not True
            or capacity["attempt_absent"] is not True
        ):
            raise ValueError("fresh exclusive capacity prerequisite absent")
        readiness = json.loads(snapshots.get(ROOT / "root-readiness-v1.json")[0])
        if (
            readiness.get("approved") is not True
            or readiness.get("schema")
            != "qwen-granite-cache-error-decomposition-root-readiness/v1"
            or readiness.get("config_sha256") != config_sha
            or readiness.get("cpu_validation")
            != snapshots.get(ROOT / "root-validate-v1.json")[1]
            or readiness.get("capacity")
            != snapshots.get(ROOT / "root-capacity-v1.json")[1]
            or any(readiness.get(k) is not v for k, v in FLAGS.items())
        ):
            raise ValueError("exact root readiness absent")
    snapshots.revalidate()
    with claim.open("xb") as stream:
        stream.write(
            canonical(
                {"stage": stage, "config_sha256": config_sha, "unix": time.time()}
            )
        )
    receipt: dict[str, Any] = {
        "schema": "qwen-granite-cache-error-decomposition-operator-receipt/v1",
        "stage": stage,
        "config_sha256": config_sha,
        "started_unix": time.time(),
        "success": False,
        **FLAGS,
    }
    try:
        if stage == "upload":
            helper.remote(
                "import pathlib,sys;pathlib.Path(sys.argv[1]).mkdir(exist_ok=False)",
                REMOTE,
            )
            snapshots.revalidate()
            for name in ("code-config-data-v1.tar.gz", "upload-manifest-v1.json"):
                subprocess.run(
                    [
                        "scp",
                        "-q",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=10",
                        str(ROOT / name),
                        helper.HOST + ":" + REMOTE + "/" + name,
                    ],
                    capture_output=True,
                    check=True,
                    timeout=120,
                )
            completed = helper.remote(
                helper.INSTALL,
                REMOTE,
                bundle["archive"]["sha256"],
                bundle["manifest"]["sha256"],
            )
        elif stage == "capacity":
            projection = json.loads(
                snapshots.get(ROOT / "resource-projection-v1.json")[0]
            )
            completed = helper.remote(
                capacity_script(helper),
                config_path,
                config_sha,
                str(projection["metadata_bytes_maximum"]),
            )
        else:
            role = "driver" if stage == "validate" else "launcher"
            code = config["code"][role]
            arguments = ["--config", config_path, "--config-sha256", config_sha]
            if stage == "validate":
                arguments += [
                    "--output",
                    config["output_root"] + "/run-v1",
                    "--validate-only",
                ]
            completed = helper.remote(
                helper.CHILD,
                "120",
                helper.PYTHON,
                "-c",
                RUN_BOUND,
                code["path"],
                code["sha256"],
                *arguments,
                timeout=150,
            )
        stdout = completed.stdout.decode()
        receipt["stdout"] = stdout
        receipt["stderr"] = completed.stderr.decode()
        result = json.loads([line for line in stdout.splitlines() if line.strip()][-1])
        if stage == "upload" and (
            result.get("installed_files") != 14
            or result.get("tensor_files") != 0
            or result.get("archive_sha256") != bundle["archive"]["sha256"]
            or result.get("manifest_sha256") != bundle["manifest"]["sha256"]
        ):
            raise ValueError("incomplete exact payload installation")
        if stage == "validate" and (
            result.get("cpu_validation_passed") is not True
            or result.get("tensor_values_loaded") != 0
            or result.get("cuda_initialized") is not False
        ):
            raise ValueError("actual CPU prerequisite failed")
        receipt.update(result=result, success=True)
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        if isinstance(error, subprocess.CalledProcessError):
            receipt.update(
                stdout=(error.stdout or b"").decode(errors="replace"),
                stderr=(error.stderr or b"").decode(errors="replace"),
                returncode=error.returncode,
            )
        raise
    finally:
        receipt["finished_unix"] = time.time()
        with receipt_path.open("xb") as stream:
            stream.write(canonical(receipt))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("freeze", "upload", "validate", "capacity", "run")
    )
    args = parser.parse_args()
    result = freeze() if args.stage == "freeze" else operate(args.stage)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
