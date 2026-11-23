#!/usr/bin/env python3
"""Prepare the complete local post-TP2 preservation and finalization workflow.

This conductor never executes scoring, audits, publication, or remote workloads. It
fails closed while inventorying immutable inputs, building the stripped 19-cell
RunPod base, assembling the three high-context lanes, preparing exact scoring,
merging the fixed 16-cell RunPod overlay, and writing one operator-reviewable script
that materializes, scores, inventories, and exactly audits the final 52-cell provider
partition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122 import (
    assemble_high_context_lanes,
    assemble_runpod_recovery,
    build_stripped_runpod_root,
    merge_overlay_specs,
    prepare_high_context_scoring,
)

FORMAT = "qwen38-post-tp2-conductor-v1"
INPUT_LABELS = (
    "item_lock",
    "lambda_root",
    "runpod_aux_root",
    "recovery_a",
    "recovery_b",
    "recovery_c",
    "tp2_base_root",
    "tp1_root",
    "tp2_shard_root",
    "preliminary_exact_spec",
)


class ConductorError(ValueError):
    """Raised when a post-TP2 workflow cannot be prepared safely and exactly."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _q(value: object) -> str:
    return shlex.quote(str(value))


def _inventory(path: Path, *, label: str) -> dict[str, Any]:
    """Return a deterministic, symlink-free inventory for one immutable input."""
    if path.is_symlink() or not path.exists():
        raise ConductorError(f"missing or non-regular {label}: {path}")
    resolved = path.resolve()
    if resolved == Path(resolved.anchor):
        raise ConductorError(f"refusing filesystem root as {label}: {resolved}")
    files: list[Path]
    if resolved.is_file():
        files = [resolved]
        base = resolved.parent
    elif resolved.is_dir():
        files = []
        for directory, dirnames, filenames in os.walk(resolved, followlinks=False):
            parent = Path(directory)
            for name in sorted((*dirnames, *filenames)):
                candidate = parent / name
                if candidate.is_symlink():
                    raise ConductorError(f"refusing symlink in {label}: {candidate}")
            files.extend(parent / name for name in sorted(filenames))
        base = resolved
    else:
        raise ConductorError(f"unsupported {label} input type: {resolved}")
    entries = []
    for file in sorted(files, key=lambda item: item.relative_to(base).as_posix()):
        if not file.is_file():
            raise ConductorError(f"non-regular file in {label}: {file}")
        entries.append({
            "path": file.relative_to(base).as_posix(),
            "bytes": file.stat().st_size,
            "sha256": _sha256(file),
        })
    if not entries:
        raise ConductorError(f"empty {label}: {resolved}")
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {
        "path": str(resolved),
        "kind": "file" if resolved.is_file() else "directory",
        "file_count": len(entries),
        "bytes": sum(entry["bytes"] for entry in entries),
        "inventory_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": entries,
    }


def _assert_distinct(paths: Mapping[str, Path], workspace: Path, destination: Path) -> None:
    resolved = {name: path.resolve() for name, path in paths.items()}
    values = list(resolved.values()) + [workspace.resolve(), destination.resolve()]
    if len(set(values)) != len(values):
        raise ConductorError("all inputs, workspace, and final destination must be distinct")
    for name, path in resolved.items():
        if workspace.resolve().is_relative_to(path) or destination.resolve().is_relative_to(path):
            raise ConductorError(f"workspace/destination must not be nested under immutable {name}: {path}")


def _render_execution_script(*, workspace: Path, destination: Path, plan: Mapping[str, Any],
                             lambda_root: Path, runpod_aux_root: Path, item_lock: Path) -> str:
    merged_spec = workspace / "merged-overlay-spec.json"
    audit_report = workspace / "exact-audit.json"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Generated preparation only. Review before executing locally.",
        f"test ! -e {_q(destination)}",
        f"test ! -e {_q(audit_report)}",
        "uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.overlay_provider_results \\",
        f"  --provider runpod --base-root {_q(plan['preserved_root'])} \\",
        f"  --overlay-spec {_q(merged_spec)} --destination {_q(destination)}",
        "",
        f"export KVT_DURABLE={_q(destination)}",
    ]
    for cell in plan["cells"]:
        base = destination / str(cell["canonical_result_relative"])
        lines.extend([
            "uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.exact_score_recovery \\",
            f"  --pipeline {_q(cell['pipeline'])} --score-key {_q(cell['score_key'])} \\",
            f"  --item-lock {_q(item_lock.resolve())} --base {_q(base)}",
            "",
        ])
    lines.extend([
        f"(cd {_q(destination)} && find results -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256) > {_q(workspace / 'scored.sha256')}",
        f"shasum -a 256 {_q(workspace / 'scored.sha256')} > {_q(workspace / 'scored.sha256.sha256')}",
        "",
        "uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.audit_provider_results \\",
        f"  --lambda-root {_q(lambda_root.resolve())} --runpod-aux-root {_q(runpod_aux_root.resolve())} \\",
        f"  --runpod-root {_q(destination)} --item-lock {_q(item_lock.resolve())} \\",
        f"  --output {_q(audit_report)}",
        f"shasum -a 256 {_q(audit_report)} > {_q(workspace / 'exact-audit.sha256')}",
        "",
    ])
    return "\n".join(lines)


def prepare(*, item_lock: Path, lambda_root: Path, runpod_aux_root: Path,
            recovery_a: Path, recovery_b: Path, recovery_c: Path,
            tp2_base_root: Path, tp1_root: Path, tp2_shard_root: Path,
            preliminary_exact_spec: Path,
            workspace: Path, destination: Path) -> dict[str, Any]:
    """Prepare all local post-TP2 artifacts, deleting the workspace on any failure."""
    inputs = {
        "item_lock": item_lock,
        "lambda_root": lambda_root,
        "runpod_aux_root": runpod_aux_root,
        "recovery_a": recovery_a,
        "recovery_b": recovery_b,
        "recovery_c": recovery_c,
        "tp2_base_root": tp2_base_root,
        "tp1_root": tp1_root,
        "tp2_shard_root": tp2_shard_root,
        "preliminary_exact_spec": preliminary_exact_spec,
    }
    workspace = workspace.resolve()
    destination = destination.resolve()
    _assert_distinct(inputs, workspace, destination)
    if workspace.exists() or workspace.is_symlink():
        raise ConductorError(f"workspace must not exist: {workspace}")
    if destination.exists() or destination.is_symlink():
        raise ConductorError(f"final destination must not exist: {destination}")

    try:
        inventories = {label: _inventory(inputs[label], label=label) for label in INPUT_LABELS}
        workspace.mkdir(parents=True)
        preservation = {
            "format": FORMAT,
            "schema_version": 1,
            "inputs": inventories,
        }
        (workspace / "preservation.json").write_text(json.dumps(preservation, indent=2, sort_keys=True) + "\n")

        stripped_root = workspace / "stripped-runpod-base"
        stripped = build_stripped_runpod_root.build(
            root_a=recovery_a, root_b=recovery_b, root_c=recovery_c,
            tp2_base_root=tp2_base_root, destination=stripped_root,
        )
        validated_tp2_shards = build_stripped_runpod_root.validate_tp2_shards(tp2_shard_root)
        recovery = {lane: workspace / f"recovery-{lane}" for lane in "abc"}
        assembly = assemble_high_context_lanes.assemble(
            preserved_root=stripped_root,
            tp1_root=tp1_root,
            tp2_root=validated_tp2_shards,
            recovery_a=recovery["a"],
            recovery_b=recovery["b"],
            recovery_c=recovery["c"],
        )
        plan = prepare_high_context_scoring.build_plan(
            item_lock=item_lock,
            preserved_root=stripped_root,
            recovery_roots=recovery,
            destination=destination,
        )
        prepared_dir = workspace / "high-context-scoring"
        prepare_high_context_scoring.write_plan(plan, prepared_dir)

        merged = merge_overlay_specs.merge_specs(
            preliminary_exact_spec=preliminary_exact_spec,
            high_context_shard_spec=prepared_dir / "overlay-spec.json",
        )
        merge_overlay_specs.write_spec(merged, workspace / "merged-overlay-spec.json")

        script = workspace / "run-reviewed-post-tp2.sh"
        script.write_text(_render_execution_script(
            workspace=workspace,
            destination=destination,
            plan=plan,
            lambda_root=lambda_root,
            runpod_aux_root=runpod_aux_root,
            item_lock=item_lock,
        ))
        script.chmod(0o755)
        report = {
            "format": FORMAT,
            "status": "prepared",
            "remote_actions": 0,
            "published": False,
            "workspace": str(workspace),
            "destination": str(destination),
            "preservation": "preservation.json",
            "assembly_format": assembly["format"],
            "stripped_root_format": stripped["format"],
            "runpod_owned_cells": stripped["owned_cells"],
            "replaced_high_context_cells": stripped["replaced_high_context_cells"],
            "high_context_cells": len(plan["cells"]),
            "merged_overlay_cells": len(merged["cells"]),
            "execution_script": script.name,
            "audit_output": "exact-audit.json",
        }
        (workspace / "conductor.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        inventory_paths = sorted(
            (path for path in workspace.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(workspace).as_posix(),
        )
        (workspace / "prepared.sha256").write_text("".join(
            f"{_sha256(path)}  {path.relative_to(workspace).as_posix()}\n" for path in inventory_paths
        ))
        return report
    except Exception:
        shutil.rmtree(workspace, ignore_errors=True)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--lambda-root", type=Path, required=True)
    parser.add_argument("--runpod-aux-root", type=Path, required=True)
    parser.add_argument("--recovery-a", type=Path, required=True)
    parser.add_argument("--recovery-b", type=Path, required=True)
    parser.add_argument("--recovery-c", type=Path, required=True)
    parser.add_argument("--tp2-base-root", type=Path, required=True)
    parser.add_argument("--tp1-root", type=Path, required=True)
    parser.add_argument("--tp2-shard-root", type=Path, required=True)
    parser.add_argument("--preliminary-exact-spec", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = prepare(**vars(args))
    except (ConductorError, build_stripped_runpod_root.StrippedRootError,
            assemble_runpod_recovery.RecoveryAssemblyError,
            assemble_high_context_lanes.LaneAssemblyError,
            prepare_high_context_scoring.PreparationError, merge_overlay_specs.MergeError,
            OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
