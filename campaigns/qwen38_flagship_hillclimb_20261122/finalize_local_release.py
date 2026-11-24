#!/usr/bin/env python3
"""Run the checksum-pinned, local-only Qwen3.8 release finalization chain.

The orchestrator accepts only already-preserved local inputs. It verifies exact frozen
file inventories before doing any work, creates every output with no-clobber tools in
the required order, runs the conductor's generated local scoring/audit script in
offline mode, then verifies that all preserved inputs are byte-for-byte unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122 import (
    materialize_tp2_preserved_roots,
    post_tp2_conductor,
    union_mapped_tp2_results,
)

FORMAT = "qwen38-local-release-orchestration-v1"
PRESERVATION_FORMAT = "qwen38-preserved-root-checksums-v1"


class OrchestrationError(RuntimeError):
    """The local finalization contract was not met exactly."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise OrchestrationError(f"{label} is missing, symlinked, or non-regular: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise OrchestrationError(f"{label} must be a JSON object: {path}")
    return value


def _root_inventory(root: Path, label: str) -> list[dict[str, Any]]:
    if root.is_symlink() or not root.is_dir():
        raise OrchestrationError(f"{label} root is missing, symlinked, or non-directory: {root}")
    root = root.resolve()
    entries: list[dict[str, Any]] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in sorted((*dirnames, *filenames)):
            candidate = parent / name
            if candidate.is_symlink():
                raise OrchestrationError(f"refusing symlink in preserved {label} root: {candidate}")
        for name in sorted(filenames):
            path = parent / name
            info = path.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise OrchestrationError(f"non-regular file in preserved {label} root: {path}")
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": info.st_size,
                "sha256": _sha256(path),
            })
    if not entries:
        raise OrchestrationError(f"preserved {label} root is empty: {root}")
    return sorted(entries, key=lambda entry: entry["path"])


def _canonical_inventory_sha256(entries: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(list(entries), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def verify_preservation(root: Path, record_path: Path, label: str) -> dict[str, Any]:
    """Verify one exact, frozen, symlink-free root inventory."""
    record = _load_object(record_path, f"{label} preservation record")
    record_format = record.get("format")
    if record_format == "kvt-h200-longbench2-preservation-v1":
        destination, digest, size = record.get("destination"), record.get("sha256"), record.get("bytes")
        if not isinstance(destination, str):
            raise OrchestrationError(f"malformed {label} preservation destination")
        preserved_file = Path(destination).resolve()
        try:
            relative = preserved_file.relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise OrchestrationError(f"{label} preservation receipt points outside its root") from exc
        raw_files: Any = [{"path": relative, "bytes": size, "sha256": digest}]
        recorded_root: Any = str(root.resolve())
    elif record_format == PRESERVATION_FORMAT:
        recorded_root = record.get("root")
        raw_files = record.get("files")
    else:
        raise OrchestrationError(f"wrong {label} preservation format")
    if not isinstance(recorded_root, str) or Path(recorded_root).resolve() != root.resolve():
        raise OrchestrationError(f"{label} preservation record points at a different root")
    if not isinstance(raw_files, list) or not raw_files:
        raise OrchestrationError(f"{label} preservation record has no files")
    expected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw_files:
        if not isinstance(entry, Mapping):
            raise OrchestrationError(f"malformed {label} preservation file entry")
        path, size, digest = entry.get("path"), entry.get("bytes"), entry.get("sha256")
        if (not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts
                or path in seen):
            raise OrchestrationError(f"unsafe or duplicate {label} preservation path: {path!r}")
        if not isinstance(size, int) or size < 0:
            raise OrchestrationError(f"invalid byte count for preserved {label} file: {path}")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise OrchestrationError(f"invalid SHA-256 for preserved {label} file: {path}")
        seen.add(path)
        expected.append({"path": path, "bytes": size, "sha256": digest})
    expected.sort(key=lambda entry: entry["path"])
    if raw_files != expected:
        raise OrchestrationError(f"{label} preservation files are not in canonical path order")
    expected_digest = _canonical_inventory_sha256(expected)
    if record_format == PRESERVATION_FORMAT and record.get("inventory_sha256") != expected_digest:
        raise OrchestrationError(f"{label} preservation inventory checksum is invalid")
    actual = _root_inventory(root, label)
    if actual != expected:
        raise OrchestrationError(f"{label} preserved root no longer matches its frozen checksums")
    return {"root": str(root.resolve()), "inventory_sha256": expected_digest, "files": expected}


def _new_outputs(paths: Mapping[str, Path]) -> None:
    resolved: dict[Path, str] = {}
    for label, path in paths.items():
        target = path.parent.resolve() / path.name
        if target in resolved:
            raise OrchestrationError(f"output paths must be distinct: {resolved[target]} and {label}")
        resolved[target] = label
        if path.exists() or path.is_symlink():
            raise OrchestrationError(f"{label} must not exist: {path}")


def _run_local_script(script: Path, *, run: Callable[..., subprocess.CompletedProcess[Any]]) -> None:
    if script.is_symlink() or not script.is_file():
        raise OrchestrationError(f"generated local execution script is missing: {script}")
    text = script.read_text()
    forbidden = ("ssh ", "scp ", "rsync ", "curl ", "wget ", "rclone ", "aws ", "gsutil ")
    if any(token in text for token in forbidden):
        raise OrchestrationError("generated execution script contains a remote-capable command")
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "UV_OFFLINE": "1",
        "UV_NO_SYNC": "1",
        "PIP_NO_INDEX": "1",
        "NO_PROXY": "*",
        "no_proxy": "*",
    }
    completed = run(["/bin/bash", str(script)], cwd=Path.cwd(), env=environment, check=False)
    if completed.returncode != 0:
        raise OrchestrationError(f"local scoring/audit script failed with exit code {completed.returncode}")


def orchestrate(*, lambda_root: Path, lambda_preservation: Path, h200_root: Path,
                h200_preservation: Path, native_root: Path, plan: Path, item_lock: Path,
                mapped_union: Path, tp2_base_root: Path, tp2_shard_root: Path,
                runpod_aux_root: Path, recovery_a: Path, recovery_b: Path,
                recovery_c: Path, tp1_root: Path, preliminary_exact_spec: Path,
                workspace: Path, destination: Path,
                run: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run) -> dict[str, Any]:
    """Execute the exact local release chain in strict no-clobber order."""
    outputs = {
        "mapped union": mapped_union,
        "TP2 base root": tp2_base_root,
        "TP2 shard root": tp2_shard_root,
        "workspace": workspace,
        "final destination": destination,
    }
    _new_outputs(outputs)
    output_targets = {path.parent.resolve() / path.name for path in outputs.values()}
    immutable_roots = {
        "lambda": lambda_root.resolve(), "h200 mapped": h200_root.resolve(),
        "native TP2": native_root.resolve(),
        "runpod auxiliary": runpod_aux_root.resolve(), "recovery A": recovery_a.resolve(),
        "recovery B": recovery_b.resolve(), "recovery C": recovery_c.resolve(),
        "TP1": tp1_root.resolve(),
    }
    if len(set(immutable_roots.values())) != len(immutable_roots):
        raise OrchestrationError("all immutable roots must be distinct")
    for output in output_targets:
        for label, root in immutable_roots.items():
            if output == root or output.is_relative_to(root):
                raise OrchestrationError(f"output must not be nested under immutable {label} root")

    frozen = {
        "lambda": verify_preservation(lambda_root, lambda_preservation, "Lambda TP2"),
        "h200": verify_preservation(h200_root, h200_preservation, "H200 LongBench2"),
    }
    try:
        union = union_mapped_tp2_results.union_mapped(
            lambda_root=lambda_root, h200_root=h200_root, plan_path=plan,
            item_lock=item_lock, destination=mapped_union,
        )
        split = materialize_tp2_preserved_roots.materialize(
            mapped_root=mapped_union, native_root=native_root, plan_path=plan,
            base_destination=tp2_base_root, shard_destination=tp2_shard_root,
        )
        prepared = post_tp2_conductor.prepare(
            item_lock=item_lock, lambda_root=lambda_root, runpod_aux_root=runpod_aux_root,
            recovery_a=recovery_a, recovery_b=recovery_b, recovery_c=recovery_c,
            tp2_base_root=tp2_base_root, tp1_root=tp1_root, tp2_shard_root=tp2_shard_root,
            preliminary_exact_spec=preliminary_exact_spec, workspace=workspace,
            destination=destination,
        )
        _run_local_script(workspace / str(prepared["execution_script"]), run=run)
        audit = workspace / str(prepared["audit_output"])
        if audit.is_symlink() or not audit.is_file():
            raise OrchestrationError(f"exact release audit was not produced: {audit}")
        audit_payload = _load_object(audit, "exact release audit")
        if audit_payload.get("status") != "ok":
            raise OrchestrationError("exact release audit did not report status=ok")
    except (ValueError, OSError) as exc:
        raise OrchestrationError(str(exc)) from exc

    final_frozen = {
        "lambda": verify_preservation(lambda_root, lambda_preservation, "Lambda TP2"),
        "h200": verify_preservation(h200_root, h200_preservation, "H200 LongBench2"),
    }
    if final_frozen != frozen:
        raise OrchestrationError("preserved input inventories changed during finalization")
    report = {
        "format": FORMAT,
        "status": "audited",
        "network_contact": False,
        "published": False,
        "order": ["verify-preserved", "mapped-union", "split-tp2", "prepare-high-context",
                  "score-high-context", "exact-release-audit", "reverify-preserved"],
        "preserved": {label: value["inventory_sha256"] for label, value in frozen.items()},
        "mapped_units": union["mapped_unit_count"],
        "completed_logical": split["completed_logical"],
        "high_context_cells": prepared["high_context_cells"],
        "audit": str(audit.resolve()),
        "audit_sha256": _sha256(audit),
    }
    receipt = workspace / "local-release-orchestration.json"
    if receipt.exists() or receipt.is_symlink():
        raise OrchestrationError(f"orchestration receipt already exists: {receipt}")
    receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "lambda-root", "lambda-preservation", "h200-root", "h200-preservation", "native-root",
        "plan",
        "item-lock", "mapped-union", "tp2-base-root", "tp2-shard-root", "runpod-aux-root",
        "recovery-a", "recovery-b", "recovery-c", "tp1-root", "preliminary-exact-spec",
        "workspace", "destination",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        report = orchestrate(**vars(parse_args(argv)))
    except OrchestrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
