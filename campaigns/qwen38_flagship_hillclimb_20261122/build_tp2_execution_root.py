#!/usr/bin/env python3
"""Build the exact local RowLog root required by the frozen TP2 plan.

The command verifies and copies five byte-exact canonical source RowLogs. The
DevEval LongBench2 base is absent by design. The 16 frozen retry units remain
represented only by their existing first-pass rows in those bases, while shard
0 is left absent until the executor writes retry outputs. It is deliberately
tied to the preserved 2026-11-23 RunPod partials and the shipped TP2 plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FORMAT = "qwen38-tp2-execution-root-v1"
PLAN_FORMAT = "qwen38-tp2-blocked-plan-v1"
EXPECTED_PLAN_UNITS = 391
DEV_LB2_RELATIVE = Path(
    "results/parity_longbench2_200@off/mapped/qwen3.5-4b__qwen3.8-27b/65bbdeca3de943e1.jsonl"
)


class BuildError(ValueError):
    """The requested root cannot be materialized without ambiguity."""


@dataclass(frozen=True)
class BaseSpec:
    relative: Path
    source_relative: Path
    sha256: str
    retry_ids: tuple[str, ...] = ()
    agreement_sources: tuple[Path, ...] = ()


BASE_SPECS = (
    BaseSpec(
        Path("results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/69043c6c6be037fd.jsonl"),
        Path("main/kvt-recovery-a/results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/69043c6c6be037fd.jsonl"),
        "f3d32ab8b5fac1278c0b43a452e30d2e988c1978b7d51e2afdf4cb3cfc4002d0",
        (
            "4needle_0-175", "8needle_0-344", "8needle_0-309", "8needle_0-370",
            "4needle_0-335", "8needle_0-395", "8needle_0-381", "8needle_0-343",
            "2needle_1-215", "4needle_1-224", "8needle_1-222", "4needle_1-241",
            "8needle_0-57",
        ),
    ),
    BaseSpec(
        Path("results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/363e78dd8e7b0361.jsonl"),
        Path("main/kvt-recovery-a/results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/363e78dd8e7b0361.jsonl"),
        "05157be31677df780c911067cf42ba7e42e8d953be60cc36035a62435395c3e6",
        ("4needle_0-163", "4needle_0-361"),
    ),
    BaseSpec(
        Path("results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/1762289dedf75aa0.jsonl"),
        Path("main/kvt-recovery-a/results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/1762289dedf75aa0.jsonl"),
        "5a6bff39629bb69aac33cb6480c44b88304b1fa63212886a8b364dfac7a87fe6",
        ("4needle_0-316",),
        (
            Path("auxb/kvt-recovery-b/results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/1762289dedf75aa0.jsonl"),
            Path("main/kvt-recovery-c/results/parity_mrcr200@off/mapped/qwen3.5-4b__qwen3.8-27b/1762289dedf75aa0.jsonl"),
        ),
    ),
    BaseSpec(
        Path("results/parity_mrcr200@off/native/qwen3.8-27b/5513c3da75df92dd.jsonl"),
        Path("main/kvt-recovery-c/results/parity_mrcr200@off/native/qwen3.8-27b/5513c3da75df92dd.jsonl"),
        "483501c29f0e26d780ecb99a3592fae5fddcc34dd431d33983155045a5d7d623",
    ),
    BaseSpec(
        Path("results/parity_longbench2_200@off/mapped/qwen3.5-4b__qwen3.8-27b/640dc53e1d51a76b.jsonl"),
        Path("auxb/kvt-recovery-b/results/parity_longbench2_200@off/mapped/qwen3.5-4b__qwen3.8-27b/640dc53e1d51a76b.jsonl"),
        "5296661bd544d0af02b03e236790b13f6cc68ed54a7c67ef94e85e3a341a87b3",
    ),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _regular_file(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise BuildError(f"unsafe source relative path: {relative}")
    current = root
    if current.is_symlink() or not current.is_dir():
        raise BuildError(f"source root is missing, symlinked, or non-directory: {root}")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise BuildError(f"refusing symlink in source path: {current}")
    if not current.is_file():
        raise BuildError(f"missing or non-regular source file: {current}")
    return current


def _read_rowlog(path: Path, expected_key: str) -> tuple[bytes, dict[str, Any], list[tuple[bytes, dict[str, Any]]]]:
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise BuildError(f"empty or torn RowLog: {path}")
    lines = data.splitlines(keepends=True)
    parsed: list[Any] = []
    for number, line in enumerate(lines, 1):
        try:
            parsed.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BuildError(f"malformed JSON at {path}:{number}: {exc}") from exc
    first = parsed[0]
    if not isinstance(first, dict) or set(first) != {"header"} or not isinstance(first["header"], dict):
        raise BuildError(f"invalid canonical RowLog header: {path}")
    header = first["header"]
    if header.get("result_key") != expected_key:
        raise BuildError(f"RowLog result_key mismatch at {path}: {header.get('result_key')!r}")
    rows: list[tuple[bytes, dict[str, Any]]] = []
    seen: set[str] = set()
    for number, (raw, value) in enumerate(zip(lines[1:], parsed[1:], strict=True), 2):
        if not isinstance(value, dict) or not isinstance(value.get("rid"), str):
            raise BuildError(f"invalid RowLog row at {path}:{number}")
        rid = value["rid"]
        if rid in seen:
            raise BuildError(f"duplicate rid {rid!r} at {path}")
        seen.add(rid)
        rows.append((raw, value))
    return lines[0], header, rows


def _load_plan(plan_path: Path) -> dict[str, Any]:
    if plan_path.is_symlink() or not plan_path.is_file():
        raise BuildError(f"missing, symlinked, or non-regular plan: {plan_path}")
    try:
        plan = json.loads(plan_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read plan {plan_path}: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("format") != PLAN_FORMAT or plan.get("schema_version") != 1:
        raise BuildError("unsupported TP2 plan")
    cells = plan.get("cells")
    if not isinstance(cells, list) or plan.get("id_count") != EXPECTED_PLAN_UNITS:
        raise BuildError("TP2 plan does not contain exactly 391 units")
    return plan


def _validate_plan_contract(plan: Mapping[str, Any]) -> None:
    expected_bases = {spec.relative.as_posix() for spec in BASE_SPECS} | {DEV_LB2_RELATIVE.as_posix()}
    observed_bases = {str(cell.get("canonical_result_relative")) for cell in plan["cells"]}
    if observed_bases != expected_bases:
        raise BuildError(f"TP2 plan result inventory changed: {sorted(observed_bases ^ expected_bases)}")
    expected_retries = {
        (spec.relative.as_posix(), item_id)
        for spec in BASE_SPECS for item_id in spec.retry_ids
    }
    observed_retries = {
        (str(cell.get("canonical_result_relative")), str(unit.get("id")))
        for cell in plan["cells"] if cell.get("source_kind") == "retry"
        for unit in cell.get("units", [])
    }
    if observed_retries != expected_retries:
        raise BuildError("frozen retry ID inventory changed")
    if sum(len(cell.get("units", [])) for cell in plan["cells"]) != EXPECTED_PLAN_UNITS:
        raise BuildError("TP2 plan unit inventory changed")


def build(*, source_root: Path, plan_path: Path, destination: Path) -> dict[str, Any]:
    """Atomically create the exact TP2 execution root."""
    if destination.exists() or destination.is_symlink():
        raise BuildError(f"destination already exists: {destination}")
    if source_root.is_symlink() or not source_root.is_dir():
        raise BuildError(f"source root is missing, symlinked, or non-directory: {source_root}")
    source_root = source_root.resolve()
    plan = _load_plan(plan_path)
    _validate_plan_contract(plan)

    prepared: list[tuple[BaseSpec, bytes]] = []
    for spec in BASE_SPECS:
        source = _regular_file(source_root, spec.source_relative)
        data = source.read_bytes()
        if _sha256_bytes(data) != spec.sha256:
            raise BuildError(f"canonical source SHA256 mismatch: {source}")
        for relative in spec.agreement_sources:
            peer = _regular_file(source_root, relative)
            if peer.read_bytes() != data:
                raise BuildError(f"canonical copies disagree: {source} != {peer}")
        _, _, rows = _read_rowlog(source, spec.relative.stem)
        if spec.retry_ids:
            by_rid = {row["rid"]: row for _, row in rows}
            for item_id in spec.retry_ids:
                row = by_rid.get(f"{item_id}|first")
                if row is None:
                    raise BuildError(f"missing required first row {item_id!r} in {source}")
                if row.get("id") != item_id or row.get("pass") != "first" or row.get("finish") != "length" or bool(row.get("looped")):
                    raise BuildError(f"required retry first row is not canonical: {item_id!r} in {source}")
                if f"{item_id}|retry" in by_rid:
                    raise BuildError(f"required retry is already completed: {item_id!r} in {source}")
        prepared.append((spec, data))

    staging = destination.parent / f".{destination.name}.materializing-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise BuildError(f"staging path already exists: {staging}")
    artifacts: list[dict[str, Any]] = []
    try:
        staging.mkdir(parents=True)
        for spec, data in prepared:
            target = staging / spec.relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            artifacts.append({"path": spec.relative.as_posix(), "bytes": len(data), "sha256": spec.sha256})
        actual = sorted(path.relative_to(staging).as_posix() for path in staging.rglob("*") if path.is_file())
        expected = sorted(artifact["path"] for artifact in artifacts)
        if actual != expected:
            raise BuildError(f"output inventory mismatch: actual={actual}, expected={expected}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        if destination.exists():
            shutil.rmtree(destination, ignore_errors=True)
        raise
    return {
        "format": FORMAT,
        "destination": str(destination),
        "base_count": len(BASE_SPECS),
        "retry_first_rows": sum(len(spec.retry_ids) for spec in BASE_SPECS),
        "artifacts": artifacts,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = build(source_root=args.source_root, plan_path=args.plan, destination=args.destination)
    except (BuildError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
