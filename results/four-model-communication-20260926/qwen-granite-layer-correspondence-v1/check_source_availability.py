"""Read-only current stat inventory; historical tensor content is not reverified."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import time

ROOT = Path("/home/ubuntu/model-mesh-20260926")
HOST = "ubuntu@192.222.58.253"
PLAN_SHA = "0543b9973bf6917bdbc66a4f834e6c8efa2d0cb3ecf0c93dc87f3ec6bd1fa3ac"
FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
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


def identity(value):
    return {key: getattr(value, key) for key in FIELDS}


def inspect_records(records, root=ROOT):
    if len(records) != 128:
        raise ValueError("requires exact 128 frozen source records")
    for key in ("case_id", "article_sha256"):
        if len({r[key] for r in records}) != 128:
            raise ValueError("duplicate " + key)
    if len({r["accepted_source_binding"]["path"] for r in records}) != 128:
        raise ValueError("duplicate source path")
    expected_roles = ["fit"] * 32 + ["selection"] * 32 + ["validation"] * 64
    if [r["audit_split"] for r in records] != expected_roles:
        raise ValueError("source role order changed")
    observations = []
    for index, record in enumerate(records):
        if record["order_index"] != index:
            raise ValueError("source order changed")
        binding = record["accepted_source_binding"]
        path = Path(binding["path"])
        if not path.is_absolute() or not path.is_relative_to(root):
            raise ValueError("source path escaped authorized root")
        if path.resolve(strict=True) != path:
            raise ValueError("source path contains symlink or noncanonical component")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size != binding["bytes"]:
                raise ValueError("source regular-file/size mismatch")
            linked = os.lstat(path)
            after = os.fstat(fd)
            if (
                not stat.S_ISREG(linked.st_mode)
                or identity(before) != identity(after)
                or identity(before) != identity(linked)
            ):
                raise ValueError("source identity changed during stat check")
            observations.append(
                {
                    "order_index": index,
                    "case_id": record["case_id"],
                    "article_sha256": record["article_sha256"],
                    "audit_split": record["audit_split"],
                    "path": str(path),
                    "stat": identity(after),
                    "historical_sha256_lineage": binding["sha256"],
                    "current_sha256_verified": False,
                    "historical_content_reverified": False,
                }
            )
        finally:
            os.close(fd)
    if (
        len({(row["stat"]["st_dev"], row["stat"]["st_ino"]) for row in observations})
        != 128
    ):
        raise ValueError("duplicate current inode across source bindings")
    return observations


def remote_main():
    raw = sys.stdin.buffer.read()
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA:
        raise ValueError("source plan digest changed in transit")
    plan = json.loads(raw)
    rows = inspect_records(plan["source_records"])
    bindings = json.loads(sys.argv[1])
    print(
        json.dumps(
            {
                "schema": "qwen-granite-layer-current-source-stat-inventory/v1",
                "checked_unix": time.time(),
                "plan": bindings["plan"],
                "script": bindings["script"],
                "counts": {
                    **plan["counts"],
                    "unique_current_inodes": 128,
                    "tensor_bytes_read": 0,
                    "historical_hashes_computed": 0,
                    "tensor_deserializations": 0,
                },
                "capacity_metadata": None,
                "path_stat_identities": rows,
                "historical_content_reverified": False,
                "current_sha256_verified": False,
                **FLAGS,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )


def validate_response(body, plan, bindings):
    if set(body) != set(plan["future_cpu_check"]["permitted_output_fields"]):
        raise ValueError("remote schema keyset changed")
    if body["schema"] != "qwen-granite-layer-current-source-stat-inventory/v1":
        raise ValueError("remote schema changed")
    if body["plan"] != bindings["plan"] or body["script"] != bindings["script"]:
        raise ValueError("remote bindings changed")
    if any(
        body[key] is not False
        for key in (*FLAGS, "historical_content_reverified", "current_sha256_verified")
    ):
        raise ValueError("remote provenance or certification changed")
    expected_counts = {
        **plan["counts"],
        "unique_current_inodes": 128,
        "tensor_bytes_read": 0,
        "historical_hashes_computed": 0,
        "tensor_deserializations": 0,
    }
    if body["counts"] != expected_counts or body["capacity_metadata"] is not None:
        raise ValueError("remote count or capacity scope changed")
    if (
        not isinstance(body["checked_unix"], (int, float))
        or not 0 < time.time() - body["checked_unix"] < 180
    ):
        raise ValueError("remote observation timestamp outside bounded check")
    rows = body["path_stat_identities"]
    if len(rows) != 128:
        raise ValueError("remote row count changed")
    seen = set()
    for row, original in zip(rows, plan["source_records"]):
        expected = {
            key: original[key]
            for key in ("order_index", "case_id", "article_sha256", "audit_split")
        }
        expected.update(
            path=original["accepted_source_binding"]["path"],
            historical_sha256_lineage=original["accepted_source_binding"]["sha256"],
            current_sha256_verified=False,
            historical_content_reverified=False,
        )
        if set(row) != set(expected) | {"stat"} or any(
            row[key] != value for key, value in expected.items()
        ):
            raise ValueError("remote source binding changed")
        if set(row["stat"]) != set(FIELDS) or any(
            type(value) is not int or value < 0 for value in row["stat"].values()
        ):
            raise ValueError("remote current stat fields changed")
        if row["stat"]["st_size"] != original["accepted_source_binding"]["bytes"]:
            raise ValueError("remote source size changed")
        seen.add((row["stat"]["st_dev"], row["stat"]["st_ino"]))
    if len(seen) != 128:
        raise ValueError("remote source inodes duplicated")


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw_path = args.output.with_suffix(".raw.json")
    if args.output.exists() or raw_path.exists():
        raise FileExistsError(args.output)
    raw = args.plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_SHA:
        raise ValueError("source plan digest changed")
    script = Path(__file__).read_text()
    remote = script.replace("    main()\n", "    remote_main()\n")
    bindings = {
        "plan": {
            "path": str(args.plan.resolve()),
            "bytes": len(raw),
            "sha256": PLAN_SHA,
        },
        "script": {
            "path": str(Path(__file__).resolve()),
            "bytes": len(script.encode()),
            "sha256": hashlib.sha256(script.encode()).hexdigest(),
        },
    }
    try:
        result = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=15",
                HOST,
                shlex.join(["python3", "-c", remote, json.dumps(bindings)]),
            ],
            input=raw,
            capture_output=True,
            timeout=120,
            check=False,
        )
        raw_receipt = {
            "returncode": result.returncode,
            "timeout": False,
            "stdout": result.stdout.decode(errors="replace"),
            "stderr": result.stderr.decode(errors="replace"),
        }
    except subprocess.TimeoutExpired as exc:
        raw_receipt = {
            "returncode": None,
            "timeout": True,
            "stdout": (exc.stdout or b"").decode(errors="replace"),
            "stderr": (exc.stderr or b"").decode(errors="replace"),
        }
        save(raw_path, raw_receipt)
        raise
    save(
        raw_path,
        {
            **raw_receipt,
            "bindings": bindings,
            "remote_script_sha256": hashlib.sha256(remote.encode()).hexdigest(),
        },
    )
    if result.returncode:
        raise RuntimeError("read-only remote check failed; see saved raw receipt")
    body = json.loads(result.stdout)
    validate_response(body, json.loads(raw), bindings)
    save(args.output, body)
    print(
        json.dumps({"output": str(args.output), "records": 128, "tensor_bytes_read": 0})
    )


if __name__ == "__main__":
    main()
