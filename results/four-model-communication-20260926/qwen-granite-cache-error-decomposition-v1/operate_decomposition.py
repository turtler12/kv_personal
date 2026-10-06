"""Freeze and operate one metadata-only cache-error diagnostic on the GH200."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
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
CPU_HELPERS = sorted(
    [
        "resource_guard",
        "roster_runtime",
        "mesh_architectures",
        "mesh_rendering",
        "continuation_scoring",
        "mesh_adapter",
        "transfer_controls",
        "transfer_runtime",
        "selected_layer_training",
        "fit_probe",
    ]
)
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
DOCUMENT_PINS = {
    "proposal.md": "60af45dcd1d2615cfee0300c0c51759ebd93ee1e6b9c169d346cf10a7ead5a06",
    "proposal-review.json": "890926c1da9f076741f5179edfa54f23bc91edb33a90bf457b123e6143361920",
    "resource-projection.json": "66f1ff0f2665376ee5a3753e510041c16a891c2b5d63f8127f0fb74a318e08a6",
    "resource-projection-review.json": "21ed33494388e637b48daf8f6de1edcb7c4ed52a9eec3b3b5fd5919d16c5ed46",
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


def false_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(k) is not v for k, v in FLAGS.items()):
        raise ValueError("qualification flags changed")


def fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable(path: Path, raw: bytes) -> dict[str, Any]:
    """Exclusively write all bytes and durably publish a metadata artifact."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        remaining = memoryview(raw)
        while remaining:
            written = os.write(fd, remaining)
            if written <= 0:
                raise OSError("metadata write made no progress")
            remaining = remaining[written:]
        os.fsync(fd)
        created = os.fstat(fd)
    finally:
        os.close(fd)
    fsync_directory(path.parent)
    current = path.lstat()
    if (current.st_dev, current.st_ino, current.st_size) != (
        created.st_dev,
        created.st_ino,
        len(raw),
    ):
        raise ValueError("published metadata identity changed")
    return binding(raw, path)


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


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
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("verdict") != "APPROVE_FIXED_E64_CACHE_ERROR_DIAGNOSTIC_CODE"
        or review.get("reviewed_by") != "/root/local_probe_review"
        or review.get("approved") is not True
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
        if (
            role in DOCUMENTS
            and hashlib.sha256(raw).hexdigest() != DOCUMENT_PINS[staged]
        ):
            raise ValueError("pinned reviewed document changed: " + local)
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
    staging = root / "upload-v1.staging"
    outputs = {
        "code-config-data-v1.tar.gz": archive_raw,
        "upload-manifest-v1.json": manifest_raw,
        "protocol-gh200-v1.json": payload["protocol-gh200-v1.json"],
    }
    if (
        destination.exists()
        or staging.exists()
        or any((root / n).exists() for n in [*outputs, "bundle-v1.json"])
    ):
        raise FileExistsError(
            "existing or partial frozen payload; preserve for inspection"
        )
    snapshots.revalidate()
    staging.mkdir(exist_ok=False)
    fsync_directory(root)
    for name, raw in payload.items():
        durable(staging / name, raw)
    for name, raw in outputs.items():
        durable(root / name, raw)
    snapshots.revalidate()
    # Verify every published byte before exposing the staged payload directory.
    for path, raw in [(staging / n, r) for n, r in payload.items()] + [
        (root / n, r) for n, r in outputs.items()
    ]:
        if helper.Snapshots().get(path)[0] != raw:
            raise ValueError("frozen publication byte verification failed")
    staging.rename(destination)
    fsync_directory(root)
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
    durable(root / "bundle-v1.json", canonical(bundle))
    return bundle


def load_bundle(helper: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    snapshots = helper.Snapshots()
    payload, config = prepare(snapshots)
    bundle = json.loads(snapshots.get(ROOT / "bundle-v1.json")[0])
    if (
        set(bundle)
        != {"schema", "config", "archive", "manifest", "files", "tensor_files", *FLAGS}
        or bundle.get("schema") != "qwen-granite-cache-error-decomposition-bundle/v1"
        or bundle.get("files") != 14
        or bundle.get("tensor_files") != 0
    ):
        raise ValueError("exact bundle contract changed")
    false_flags(bundle)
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
    if (
        set(manifest)
        != {"schema", "remote_directory", "contains_tensors", "files", *FLAGS}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != REMOTE + "/code-v1"
        or manifest.get("contains_tensors") is not False
        or manifest["files"]
        != {n: binding(raw, REMOTE + "/code-v1/" + n) for n, raw in payload.items()}
    ):
        raise ValueError("frozen manifest changed")
    false_flags(manifest)
    return snapshots, bundle, config


def capacity_script(helper: Any) -> str:
    needle = "p['tensor_budget']['native_reference_bytes_maximum']"
    if helper.CAPACITY.count(needle) != 1:
        raise ValueError("accepted capacity template changed")
    # Metadata upper bound is supplied as a literal from the verified projection.
    source = helper.CAPACITY.replace(needle, "int(sys.argv[3])")
    label = "'observed_unix':time.time(),"
    if source.count(label) != 1:
        raise ValueError("accepted capacity output template changed")
    return source.replace(label, label + "'gpu_uuid':p['cuda']['gpu_uuid'],")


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


RECEIPT_KEYS = {
    "schema",
    "stage",
    "config_sha256",
    "config",
    "bundle",
    "code_review",
    "started_unix",
    "finished_unix",
    "success",
    "evidence",
    "result",
    "error_type",
    "error",
    *FLAGS,
}


def validate_result(
    stage: str,
    value: Mapping[str, Any],
    config: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> None:
    sha = bundle["config"]["sha256"]
    if stage == "upload":
        if value != {
            "installed_files": 14,
            "archive_sha256": bundle["archive"]["sha256"],
            "manifest_sha256": bundle["manifest"]["sha256"],
            "tensor_files": 0,
        }:
            raise ValueError("exact installation receipt changed")
    elif stage == "validate":
        expected = {
            "schema": "qwen-granite-cache-error-decomposition-cpu-validation/v1",
            "config_sha256": sha,
            "cpu_validation_passed": True,
            "cases_planned": 64,
            "endpoint_case_executions_planned": 128,
            "accepted_cases_verified": 64,
            "source_files_statted": 64,
            "checkpoint_files_statted": 3,
            "native_reference_files_statted": 64,
            "tensor_values_loaded": 0,
            "gpu_started": False,
            "torch_imported": True,
            "imported_helpers": CPU_HELPERS,
            "cuda_initialized": False,
            **FLAGS,
        }
        if value != expected or any(
            type(value.get(k)) is not type(v) for k, v in expected.items()
        ):
            raise ValueError("actual CPU prerequisite contract failed")
    elif stage == "capacity":
        expected_keys = {
            "observed_unix",
            "gpu_uuid",
            "free_bytes",
            "host_available_bytes",
            "disk_free_bytes",
            "gpu_owners",
            "lock_free",
            "lock",
            "attempt_absent",
        }
        if (
            set(value) != expected_keys
            or not finite(value["observed_unix"])
            or value["gpu_uuid"] != config["cuda"]["gpu_uuid"]
            or value["gpu_owners"] != ""
            or value["lock_free"] is not True
            or value["attempt_absent"] is not True
            or value["lock"] != config["lock"]
        ):
            raise ValueError("exact capacity contract failed")
        for key, minimum in {
            "free_bytes": config["cuda"]["minimum_free_bytes"],
            "host_available_bytes": config["cuda"]["minimum_host_available_bytes"],
            "disk_free_bytes": config["cuda"]["disk_reserve_bytes"] + (10 << 20),
        }.items():
            if type(value[key]) is not int or value[key] < minimum:
                raise ValueError("capacity below accepted limit: " + key)
    elif stage == "run":
        keys = {"schema", "config_sha256", "monitor_pid", "output", "unix", *FLAGS}
        dispatch = value.get("dispatch", {})
        proof = value.get("proof", {})
        if (
            set(value) != {"dispatch", "proof"}
            or set(dispatch) != keys
            or dispatch.get("schema")
            != "qwen-granite-cache-error-decomposition-dispatch/v1"
            or dispatch.get("config_sha256") != sha
            or dispatch.get("output") != config["output_root"] + "/run-v1"
            or type(dispatch.get("monitor_pid")) is not int
            or dispatch["monitor_pid"] <= 1
            or not finite(dispatch.get("unix"))
        ):
            raise ValueError("exact diagnostic dispatch contract failed")
        false_flags(dispatch)
        expected_arguments = [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            config["code"]["launcher"]["path"],
            "--config",
            REMOTE + "/code-v1/protocol-gh200-v1.json",
            "--config-sha256",
            sha,
            "--monitor",
        ]
        expected_monitor = {
            **dispatch,
            "schema": "qwen-granite-cache-error-decomposition-monitor-launch/v1",
            "arguments": expected_arguments,
        }
        process = proof.get("process_arguments", [])
        if (
            set(proof)
            != {"dispatch", "monitor_launch", "process_arguments", "monitor_alive"}
            or proof["dispatch"] != dispatch
            or proof["monitor_launch"] != expected_monitor
            or proof["monitor_alive"] is not True
            or len(process) != len(expected_arguments)
            or process[0] != expected_arguments[0]
            or not process[1].startswith("/proc/self/fd/")
            or process[2:] != expected_arguments[2:]
        ):
            raise ValueError("exact live monitor proof failed")
    else:
        raise ValueError("unknown stage result")


MONITOR_PROOF = """import json,pathlib,os,sys,stat
root=pathlib.Path(sys.argv[1]);result={}
for key,name in [('dispatch','dispatch.json'),('monitor_launch','monitor-launch.json')]:
 p=root/name;fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  a=os.fstat(fd);assert stat.S_ISREG(a.st_mode) and a.st_size<8192
  raw=os.read(fd,8192);b=os.fstat(fd);c=p.lstat()
  identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
  assert identity(a)==identity(b)==identity(c) and len(raw)==a.st_size
 finally:os.close(fd)
 result[key]=json.loads(raw)
pid=result['dispatch']['monitor_pid'];os.kill(pid,0)
result['process_arguments']=[x.decode() for x in pathlib.Path('/proc',str(pid),'cmdline').read_bytes().split(bytes([0])) if x]
result['monitor_alive']=True
print(json.dumps(result,sort_keys=True))
"""


def validate_receipt(
    record: Mapping[str, Any],
    stage: str,
    snapshots: Any,
    config: Mapping[str, Any],
    bundle: Mapping[str, Any],
) -> None:
    if (
        set(record) != RECEIPT_KEYS
        or record.get("schema")
        != "qwen-granite-cache-error-decomposition-operator-receipt/v1"
        or record.get("stage") != stage
        or record.get("success") is not True
        or record.get("config_sha256") != bundle["config"]["sha256"]
        or record.get("config") != bundle["config"]
        or record.get("bundle") != snapshots.get(ROOT / "bundle-v1.json")[1]
        or record.get("code_review")
        != snapshots.get(ROOT / "code-independent-review-v1.json")[1]
        or record.get("error_type") is not None
        or record.get("error") is not None
        or not finite(record.get("started_unix"))
        or not finite(record.get("finished_unix"))
        or record["finished_unix"] < record["started_unix"]
    ):
        raise ValueError("successful exact prerequisite absent: " + stage)
    false_flags(record)
    expected_actions = {
        "upload": ["mkdir", "archive", "manifest", "install"],
        "validate": ["validate"],
        "capacity": ["capacity"],
        "run": ["run", "monitor-proof"],
    }[stage]
    evidence = record.get("evidence")
    if (
        not isinstance(evidence, list)
        or [x.get("action") for x in evidence] != expected_actions
    ):
        raise ValueError("exact stage evidence inventory changed")
    parsed = []
    for item in evidence:
        if (
            set(item) != {"action", "returncode", "stdout", "stderr"}
            or item["returncode"] != 0
        ):
            raise ValueError("stage raw evidence contract changed")
        raw = b""
        for stream in ("stdout", "stderr"):
            expected_path = ROOT / f"{stage}-v1.{item['action']}.{stream}"
            current_raw, current = snapshots.get(expected_path)
            if current != item[stream]:
                raise ValueError("detached stage raw evidence")
            if stream == "stdout":
                raw = current_raw
        if item["action"] in {
            "install",
            "validate",
            "capacity",
            "run",
            "monitor-proof",
        }:
            parsed.append(json.loads([x for x in raw.splitlines() if x.strip()][-1]))
    expected_result = (
        {"dispatch": parsed[0], "proof": parsed[1]} if stage == "run" else parsed[-1]
    )
    if record["result"] != expected_result:
        raise ValueError("receipt detached from raw external evidence")
    validate_result(stage, record["result"], config, bundle)


def operate(stage: str) -> dict[str, Any]:
    helper = transport()
    snapshots, bundle, config = load_bundle(helper)
    snapshots.get(ROOT / "test_operate_decomposition.py")
    config_path = REMOTE + "/code-v1/protocol-gh200-v1.json"
    config_sha = bundle["config"]["sha256"]
    if stage not in {"upload", "validate", "capacity", "run"}:
        raise ValueError("unsupported operation")
    receipt_path = ROOT / ("root-" + stage + "-v1.json")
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
        validate_receipt(record, prerequisite, snapshots, config, bundle)
        previous[prerequisite] = record
    if stage == "run":
        capacity = previous["capacity"]["result"]
        if not 0 <= time.time() - capacity["observed_unix"] <= 300:
            raise ValueError("fresh capacity prerequisite absent")
        readiness = json.loads(snapshots.get(ROOT / "root-readiness-v1.json")[0])
        expected = {
            "schema": "qwen-granite-cache-error-decomposition-root-readiness/v1",
            "verdict": "APPROVE_ONE_FIXED_DIAGNOSTIC_RUN",
            "approved": True,
            "reviewed_by": "/root",
            "config_sha256": config_sha,
            "cpu_validation": snapshots.get(ROOT / "root-validate-v1.json")[1],
            "capacity": snapshots.get(ROOT / "root-capacity-v1.json")[1],
            **FLAGS,
        }
        if readiness != expected:
            raise ValueError("exact root readiness absent")
    snapshots.revalidate()
    durable(
        ROOT / (stage + "-v1.claim"),
        canonical({"stage": stage, "config_sha256": config_sha, "unix": time.time()}),
    )
    receipt: dict[str, Any] = {
        "schema": "qwen-granite-cache-error-decomposition-operator-receipt/v1",
        "stage": stage,
        "config_sha256": config_sha,
        "config": bundle["config"],
        "bundle": snapshots.get(ROOT / "bundle-v1.json")[1],
        "code_review": snapshots.get(ROOT / "code-independent-review-v1.json")[1],
        "started_unix": time.time(),
        "finished_unix": None,
        "success": False,
        "evidence": [],
        "result": None,
        "error_type": None,
        "error": None,
        **FLAGS,
    }

    def action(name: str, call: Any) -> Any:
        snapshots.revalidate()
        failure = None
        completed = None
        try:
            completed = call()
            stdout, stderr, returncode = (
                completed.stdout,
                completed.stderr,
                completed.returncode,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            failure = error
            stdout, stderr = error.stdout or b"", error.stderr or b""
            returncode = (
                error.returncode
                if isinstance(error, subprocess.CalledProcessError)
                else 124
            )
        evidence = {
            "action": name,
            "returncode": returncode,
            "stdout": durable(ROOT / f"{stage}-v1.{name}.stdout", stdout),
            "stderr": durable(ROOT / f"{stage}-v1.{name}.stderr", stderr),
        }
        receipt["evidence"].append(evidence)
        snapshots.revalidate()
        if failure is not None:
            raise failure
        if completed is None:
            raise RuntimeError("action produced no process result")
        return completed

    try:
        if stage == "upload":
            action(
                "mkdir",
                lambda: helper.remote(
                    "import pathlib,sys;pathlib.Path(sys.argv[1]).mkdir(exist_ok=False)",
                    REMOTE,
                ),
            )
            for label, name in (
                ("archive", "code-config-data-v1.tar.gz"),
                ("manifest", "upload-manifest-v1.json"),
            ):
                action(
                    label,
                    lambda name=name: subprocess.run(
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
                    ),
                )
            completed = action(
                "install",
                lambda: helper.remote(
                    helper.INSTALL,
                    REMOTE,
                    bundle["archive"]["sha256"],
                    bundle["manifest"]["sha256"],
                ),
            )
        elif stage == "capacity":
            projection = json.loads(
                snapshots.get(ROOT / "resource-projection-v1.json")[0]
            )
            completed = action(
                stage,
                lambda: helper.remote(
                    capacity_script(helper),
                    config_path,
                    config_sha,
                    str(projection["metadata_bytes_maximum"]),
                ),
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
            completed = action(
                stage,
                lambda: helper.remote(
                    helper.CHILD,
                    "120",
                    helper.PYTHON,
                    "-c",
                    RUN_BOUND,
                    code["path"],
                    code["sha256"],
                    *arguments,
                    timeout=150,
                ),
            )
        result = json.loads(
            [line for line in completed.stdout.splitlines() if line.strip()][-1]
        )
        if stage == "run":
            proof = action(
                "monitor-proof",
                lambda: helper.remote(MONITOR_PROOF, config["output_root"]),
            )
            result = {"dispatch": result, "proof": json.loads(proof.stdout)}
        validate_result(stage, result, config, bundle)
        receipt.update(result=result, success=True)
        snapshots.revalidate()
    except BaseException as error:
        receipt.update(success=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt["finished_unix"] = time.time()
        durable(receipt_path, canonical(receipt))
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
