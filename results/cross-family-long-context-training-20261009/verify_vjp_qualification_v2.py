"""Recount VJP evidence while admitting one exact source-bundle relocation.

Qualification and capacity packages contain identical reviewed source bytes at
different absolute roots.  Only the nested canonical qualification
``current_runtime_source_sha256`` paths may relocate; entry names, SHA256s and
every other proof field remain exact.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import vjp_qualification_runner_v1 as qualification


def _normalize_canonical_source_relocation(value: Any) -> dict[str, Any]:
    """Replace one exact nested source inventory with its validated digests."""

    if not isinstance(value, dict):
        raise ValueError("VJP prerequisite proof differs")
    normalized = copy.deepcopy(value)
    canonical = normalized.get("canonical_qualification")
    if not isinstance(canonical, dict):
        raise ValueError("VJP canonical prerequisite proof differs")
    sources = canonical.get("current_runtime_source_sha256")
    canonical["current_runtime_source_sha256"] = (
        qualification.capacity.predecessor._source_digests(sources)
    )
    return normalized


def _validate_recorded_leases(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"campaign", "gpus"}:
        raise ValueError("VJP qualification lease receipt differs")
    receipts = [value["campaign"]]
    gpus = value["gpus"]
    if not isinstance(gpus, dict) or set(gpus) != {str(index) for index in range(8)}:
        raise ValueError("VJP qualification GPU lease receipt differs")
    receipts.extend(gpus[str(index)] for index in range(8))
    if any(
        not isinstance(receipt, dict)
        or set(receipt) != {"path", "fd", "device", "inode"}
        or not isinstance(receipt["path"], str)
        or type(receipt["fd"]) is not int
        or type(receipt["device"]) is not int
        or type(receipt["inode"]) is not int
        for receipt in receipts
    ):
        raise ValueError("VJP qualification inherited lease geometry differs")


def _expected_numerical_policy(q: Any) -> dict[str, Any]:
    return {
        "torch_num_threads": 8,
        "torch_seed": q.training.NUMERICAL_SEED,
        "python_random_seed": q.training.NUMERICAL_SEED,
        "float32_matmul_precision": "highest",
        "cuda_matmul_allow_tf32": False,
        "cuda_initialized": False,
    }


def verify_vjp_qualification(
    done_path: Path, expected_sha256: str
) -> dict[str, Any]:
    q = qualification
    if (
        not q.capacity.predecessor._sha256_value(expected_sha256)
        or done_path.name != "DONE.json"
        or not done_path.is_file()
        or done_path.is_symlink()
        or q.sha(done_path) != expected_sha256
    ):
        raise ValueError(
            "VJP qualification requires its actual external completed DONE digest"
        )
    folder = done_path.parent
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("VJP qualification folder must be a regular directory")
    reports = folder / "reports"
    if not reports.is_dir() or reports.is_symlink():
        raise ValueError("VJP qualification reports directory differs")
    if any((folder / name).exists() for name in ("FAILED.json", "PARTIAL.json")):
        raise ValueError("Failed or partial VJP qualification cannot admit capacity")
    names = {"DONE.json", "RESULT.json", "RESERVED.json"} | {
        f"reports/configuration-{i:02d}.json" for i in range(16)
    }
    if {
        str(p.relative_to(folder))
        for p in folder.rglob("*")
        if p.is_file() or p.is_symlink()
    } != names:
        raise ValueError("VJP numerical evidence file inventory differs")
    for name in names:
        p = folder / name
        if not p.is_file() or p.is_symlink():
            raise ValueError("VJP evidence must be regular files")
    done, result, reserved = (
        q.read(folder / name) for name in ("DONE.json", "RESULT.json", "RESERVED.json")
    )
    policy = q.load_policy()
    sources = q.source_index()
    digests = q.capacity.predecessor._source_digests
    for value in (done, result, reserved):
        if (
            value.get("schema_version") != q.SCHEMA
            or value.get("policy_sha256") != q.hash_json(policy)
            or digests(value.get("source_sha256")) != digests(sources)
            or any(value.get(key) is not flag for key, flag in q.FLAGS.items())
        ):
            raise ValueError("VJP source/policy/scope differs")
    if any(value.get("source_sha256") != reserved.get("source_sha256") for value in (done, result)):
        raise ValueError("VJP source chain differs across terminal artifacts")
    if (
        done.get("status") != q.STATUS
        or result.get("status") != q.STATUS
        or reserved.get("status") != "reserved"
        or done.get("all_predeclared_configurations_passed") is not True
        or reserved.get("machine_sha256") != q.original.MACHINE_SHA256
        or done.get("result_sha256") != q.sha(folder / "RESULT.json")
        or done.get("reservation_sha256") != q.sha(folder / "RESERVED.json")
        or result.get("reservation_sha256") != done["reservation_sha256"]
        or reserved.get("policy") != policy
    ):
        raise ValueError("VJP terminal chain or host differs")
    if any(
        result.get(key) != value for key, value in reserved.items() if key != "status"
    ):
        raise ValueError("VJP result changed its reserved admission")
    runtime = reserved.get("runtime", {})
    if (
        runtime.get("cuda_initialized") is not False
        or runtime.get("packages") != q.training.RUNTIME_VERSIONS
        or not str(runtime.get("python")).startswith("3.10.")
    ):
        raise ValueError("VJP qualification runtime differs")
    if reserved.get("numerical_policy") != _expected_numerical_policy(q):
        raise ValueError("VJP qualification numerical policy differs")
    _validate_recorded_leases(reserved.get("leases"))
    if reserved.get("execution_policy") != q.capacity.verify_execution_policy():
        raise ValueError("VJP execution policy differs")
    proof = q.admission(
        q.original.ROOT / "canonical-qualification-v3/DONE.json",
        q.original.ROOT / "public-capacity-v7/FAILED.json",
    )
    if _normalize_canonical_source_relocation(
        reserved.get("admission")
    ) != _normalize_canonical_source_relocation(proof):
        raise ValueError("VJP prerequisite proof changed")
    records = result.get("matrix", {}).get("records")
    q.validate_matrix_records(records, policy)
    if result["matrix"].get("all_predeclared_configurations_passed") is not True:
        raise ValueError("VJP matrix did not pass")
    hashes = {
        f"configuration-{i:02d}.json": q.sha(
            folder / "reports" / f"configuration-{i:02d}.json"
        )
        for i in range(16)
    }
    if done.get("reports_sha256") != hashes or result.get("reports_sha256") != hashes:
        raise ValueError("VJP raw report hashes differ")
    for i, record in enumerate(records):
        value = q.read(folder / "reports" / f"configuration-{i:02d}.json")
        if value != {"schema_version": q.SCHEMA, "report": record, **q.FLAGS}:
            raise ValueError("VJP raw report and aggregate differ")
    times = [
        proof["capacity_v7_finished"],
        reserved.get("started"),
        result.get("finished"),
        done.get("finished"),
    ]
    if any(
        type(t) not in (int, float) or not math.isfinite(t) for t in times
    ) or times != sorted(times):
        raise ValueError("VJP evidence chronology differs")
    return {
        "done_path": str(done_path),
        "done_sha256": expected_sha256,
        "result_sha256": done["result_sha256"],
        "reservation_sha256": done["reservation_sha256"],
        "reports_sha256": hashes,
        "source_sha256": digests(sources),
        "policy_sha256": q.hash_json(policy),
        "configurations": 16,
        "precisions": ["fp32", "bf16"],
        "all_predeclared_configurations_passed": True,
        "capacity_claimed": False,
        "finished": done["finished"],
    }


# Backwards-compatible local name for the root-authored draft API.
verify = verify_vjp_qualification


__all__ = ["verify", "verify_vjp_qualification"]
