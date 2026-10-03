"""One-shot CUDA resource smoke for the frozen supervised initializer."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import traceback
from typing import Any, Mapping


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SCHEMA = "qwen-phi-supervised-init-resource-smoke/v1"
EXPECTED = {
    "rows": 6491,
    "input_width": 6144,
    "output_width": 6144,
    "rank": 256,
    "ridge_fraction": 0.01,
    "chunk_rows": 128,
    "seed": 2026100211,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value: Mapping[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def query_gpu() -> tuple[int, list[dict[str, Any]]]:
    free = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    rows = []
    for line in processes.stdout.splitlines():
        if line.strip():
            gpu, pid, memory = (part.strip() for part in line.split(","))
            rows.append({"gpu_uuid": gpu, "pid": int(pid), "memory_mib": int(memory)})
    gpu, memory = (part.strip() for part in free.stdout.splitlines()[0].split(","))
    return int(memory) * 1024 * 1024, [row for row in rows if row["gpu_uuid"] == gpu]


def validate_protocol(
    protocol: Mapping[str, Any], path: Path, expected_sha: str
) -> None:
    if sha256(path) != expected_sha:
        raise ValueError("protocol digest changed")
    expected_keys = {
        "schema",
        "output_root",
        "timeout_seconds",
        "shape",
        "cuda",
        "lock",
        "code",
        "flags",
    }
    if (
        set(protocol) != expected_keys
        or protocol.get("schema")
        != "qwen-phi-supervised-init-resource-smoke-protocol/v1"
        or protocol.get("timeout_seconds") != 600
        or protocol.get("shape") != EXPECTED
        or protocol.get("flags") != FLAGS
        or protocol.get("cuda")
        != {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "protected_pid": 25085,
            "minimum_free_bytes": 50 * 1024**3,
            "allocator_limit_bytes": 12 * 1024**3,
            "process_ceiling_bytes": 16 * 1024**3,
            "host_rss_ceiling_bytes": 32 * 1024**3,
        }
        or protocol.get("lock")
        != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
    ):
        raise ValueError("protocol contract changed")
    for name, record in protocol["code"].items():
        local = path.parent / name
        if (
            set(record) != {"path", "bytes", "sha256"}
            or Path(record["path"]).name != name
        ):
            raise ValueError("code binding changed")
        if local.stat().st_size != record["bytes"] or sha256(local) != record["sha256"]:
            raise ValueError(f"staged code changed: {name}")


def acquire_and_admit(protocol: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    lock_path = Path(protocol["lock"]["path"])
    stat = lock_path.stat()
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
        raise ValueError("persistent lock identity changed")
    stream = lock_path.open("rb")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        free, owners = query_gpu()
        cuda = protocol["cuda"]
        if free < cuda["minimum_free_bytes"]:
            raise RuntimeError("GPU free-memory admission failed")
        expected = (
            [
                {
                    "gpu_uuid": cuda["gpu_uuid"],
                    "pid": cuda["protected_pid"],
                    "memory_mib": owners[0]["memory_mib"],
                }
            ]
            if len(owners) == 1 and owners[0]["pid"] == cuda["protected_pid"]
            else None
        )
        if expected is None or owners != expected:
            raise RuntimeError("GPU owner admission failed")
        return stream, {"free_bytes": free, "owners": owners, **FLAGS}
    except BaseException:
        stream.close()
        raise


def numerical_body(protocol: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    import supervised_initializer

    shape = protocol["shape"]
    generator = torch.Generator(device="cuda:0").manual_seed(shape["seed"])
    x = torch.randn(
        (shape["rows"], shape["input_width"]),
        generator=generator,
        device="cuda:0",
        dtype=torch.float32,
    )
    y = torch.randn(
        (shape["rows"], shape["output_width"]),
        generator=generator,
        device="cuda:0",
        dtype=torch.float32,
    )
    started = time.monotonic()
    result = supervised_initializer.fit_supervised_reduced_rank_ridge(
        x,
        y,
        rank=shape["rank"],
        ridge_fraction=shape["ridge_fraction"],
        chunk_rows=shape["chunk_rows"],
    )
    wall = time.monotonic() - started
    evidence = {
        "shape": shape,
        "encoder_shape": list(result.encoder.shape),
        "decoder_shape": list(result.decoder.shape),
        "encoder_dtype": str(result.encoder.dtype),
        "decoder_dtype": str(result.decoder.dtype),
        "diagnostics": result.diagnostics,
        "wall_seconds": wall,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "gpu_owners_after": query_gpu()[1],
        "synthetic_only": True,
        "models_loaded": False,
        "captures_loaded": False,
        **FLAGS,
    }
    if (
        evidence["encoder_shape"] != [shape["input_width"], shape["rank"]]
        or evidence["decoder_shape"] != [shape["rank"], shape["output_width"]]
        or evidence["encoder_dtype"] != "torch.float32"
        or evidence["decoder_dtype"] != "torch.float32"
        or evidence["peak_reserved_bytes"] > protocol["cuda"]["allocator_limit_bytes"]
    ):
        raise ValueError("production-shape factors changed")
    return evidence


def cleanup(torch: Any) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    value = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    value["strict_zero"] = value["allocated_bytes"] == value["reserved_bytes"] == 0
    return value


def run_cuda(protocol: Mapping[str, Any], holder: dict[str, Any]) -> dict[str, Any]:
    import torch

    holder["torch"] = torch
    torch.set_num_threads(8)
    torch.manual_seed(protocol["shape"]["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["cuda"]["allocator_limit_bytes"] / total
    )
    return numerical_body(protocol, torch)


def execute(protocol: Mapping[str, Any], protocol_sha: str) -> dict[str, Any]:
    lock, admission = acquire_and_admit(protocol)
    output = Path(protocol["output_root"]) / "run-v1"
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "RUN.json",
        {
            "schema": SCHEMA,
            "pid": os.getpid(),
            "protocol_sha256": protocol_sha,
            **FLAGS,
        },
    )
    write(output / "admission.json", admission)
    primary: BaseException | None = None
    primary_record: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    cleanup_record: dict[str, Any] | None = None
    cleanup_error: BaseException | None = None
    primary_evidence_error: BaseException | None = None
    holder: dict[str, Any] = {}
    try:
        try:
            evidence = run_cuda(protocol, holder)
        except BaseException as exception:
            primary = exception
            primary_record = {
                "type": type(exception).__name__,
                "message": str(exception),
                "traceback": traceback.format_exc(),
            }
            try:
                write(output / "primary-error.json", primary_record)
            except BaseException as evidence_exception:
                primary_evidence_error = evidence_exception.with_traceback(None)
            traceback.clear_frames(exception.__traceback__)
            exception.__traceback__ = None
        if "torch" in holder:
            try:
                cleanup_record = cleanup(holder["torch"])
                write(output / "cleanup.json", cleanup_record)
                if cleanup_record["strict_zero"] is not True:
                    raise RuntimeError("smoke cleanup was not strict-zero")
            except BaseException as exception:
                cleanup_error = exception.with_traceback(None)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    if primary is not None:
        if cleanup_error is not None:
            raise primary from cleanup_error
        if primary_evidence_error is not None:
            raise primary from primary_evidence_error
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
    if evidence is None or cleanup_record is None:
        raise RuntimeError("smoke evidence was not produced")
    write(output / "result.json", evidence)
    work = {
        "schema": SCHEMA,
        "protocol_sha256": protocol_sha,
        "result": binding(output / "result.json"),
        "cleanup": binding(output / "cleanup.json"),
        "exit_status": 0,
        **FLAGS,
    }
    write(output / "WORK-COMPLETE.json", work)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol, args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "protocol_sha256": args.protocol_sha256,
                    "cpu_validation_passed": True,
                    "gpu_started": False,
                },
                sort_keys=True,
            )
        )
        return 0
    try:
        execute(protocol, args.protocol_sha256)
    except BaseException as exception:
        output = Path(protocol["output_root"]) / "run-v1"
        receipt_error: BaseException | None = None
        if output.is_dir() and not (output / "FAILED.json").exists():
            try:
                write(
                    output / "FAILED.json",
                    {
                        "type": type(exception).__name__,
                        "message": str(exception),
                        **FLAGS,
                    },
                )
            except BaseException as failure:
                receipt_error = failure.with_traceback(None)
        if receipt_error is not None:
            raise exception from receipt_error
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
