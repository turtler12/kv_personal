#!/usr/bin/env python3
"""Derive fail-closed lock-exact preliminary overlay roots and retry plans.

The command is campaign-scoped. It reads the fixed ten-cell preliminary overlay
spec, never mutates source roots, filters result rows to schema-v2 lock IDs,
drops only unfinished placeholder rows, strips inline score fields only for
externally scored evaluations, and retains only the configured canonical score
RowLog. It emits an overlay spec only when every derived cell passes
``audit_provider_results.audit_cell``. Otherwise it emits an exact missing-ID
retry manifest and guarded commands without executing remote work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.frozen_scoring_parity_20261122.extract_evidence import canonical_arm
from campaigns.qwen38_flagship_hillclimb_20261122.audit_provider_results import (
    AuditError,
    audit_cell,
    load_lock,
)
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import Candidate
from campaigns.qwen38_flagship_hillclimb_20261122.merge_overlay_specs import (
    PRELIMINARY_IDENTITIES,
)
from kvt.config.load import load_evals
from kvt.scoring.base import score_file_name
from kvt.scoring.common import text_sha
from kvt.store.rowlog import shard_paths

FORMAT = "qwen38-preliminary-exact-repair-v1"
RETRY_FORMAT = "qwen38-preliminary-missing-retry-v1"
SPEC_FORMAT = "qwen38-provider-overlay-spec-v1"
PROVIDER = "runpod"
PIPELINE = "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-20261122.toml"


class RepairError(ValueError):
    """Raised when a preliminary cell cannot be derived unambiguously."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rowlog(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if path.is_symlink() or not path.is_file():
        raise RepairError(f"missing or non-regular RowLog: {path}")
    data = path.read_bytes()
    if not data or not data.endswith(b"\n"):
        raise RepairError(f"empty or torn RowLog: {path}")
    values: list[Any] = []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            values.append(json.loads(line))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RepairError(f"malformed JSON at {path}:{number}: {exc}") from exc
    header = values[0].get("header") if isinstance(values[0], Mapping) else None
    if not isinstance(header, Mapping):
        raise RepairError(f"RowLog lacks header: {path}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, value in enumerate(values[1:], 2):
        if not isinstance(value, dict) or not isinstance(value.get("rid"), str):
            raise RepairError(f"malformed row at {path}:{number}")
        if value["rid"] in seen:
            raise RepairError(f"duplicate rid {value['rid']!r} in {path}")
        seen.add(value["rid"])
        rows.append(value)
    return dict(header), rows


def write_rowlog(path: Path, header: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps({"header": header}, sort_keys=True, separators=(",", ":")) + "\n")
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def load_spec(path: Path) -> list[dict[str, str]]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RepairError(f"cannot read preliminary spec {path}: {exc}") from exc
    cells = value.get("cells") if isinstance(value, Mapping) and value.get("format") == SPEC_FORMAT else None
    if not isinstance(cells, list):
        raise RepairError(f"spec must use format {SPEC_FORMAT!r}")
    found: dict[tuple[str, str], dict[str, str]] = {}
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise RepairError("spec contains a malformed cell")
        fields = {name: cell.get(name) for name in ("provider", "mode", "eval_id", "arm", "root", "result_key")}
        if fields["provider"] != PROVIDER or fields["mode"] != "exact" or not all(
            isinstance(fields[name], str) and fields[name] for name in ("eval_id", "arm", "root", "result_key")
        ):
            raise RepairError(f"invalid preliminary cell: {cell}")
        identity = (str(fields["eval_id"]), str(fields["arm"]))
        if identity in found:
            raise RepairError(f"duplicate preliminary cell {identity}")
        found[identity] = {name: str(value) for name, value in fields.items()}
    if set(found) != set(PRELIMINARY_IDENTITIES):
        raise RepairError("spec does not contain exactly the fixed ten preliminary cells")
    return [found[identity] for identity in PRELIMINARY_IDENTITIES]


def discover_base(root: Path, eval_id: str, arm: str, result_key: str) -> Path:
    results = root / "results"
    if root.is_symlink() or not results.is_dir() or results.is_symlink():
        raise RepairError(f"source root has no regular results directory: {root}")
    matches: list[Path] = []
    for path in sorted(results.rglob(f"{result_key}.jsonl")):
        if any(part.endswith(".scores") for part in path.parts):
            continue
        header, _ = read_rowlog(path)
        if header.get("eval_id") == eval_id and header.get("result_key") == result_key and canonical_arm(header) == arm:
            matches.append(path)
    if len(matches) != 1:
        raise RepairError(f"expected one source for {eval_id} {arm} {result_key}, found {matches}")
    return matches[0]


def scorer_names() -> dict[str, str | None]:
    return {eval_id: evaluation.scorer for eval_id, evaluation in load_evals().evals.items()}


def result_identity(row: Mapping[str, Any], path: Path) -> str:
    item_id, pass_, text = row.get("id"), row.get("pass"), row.get("text")
    if not isinstance(item_id, str) or not isinstance(pass_, str) or not isinstance(text, str):
        raise RepairError(f"selected result lacks score identity: {path}:{row.get('rid')}")
    return f"{item_id}|{pass_}|{text_sha(text)}"


def derive_cell(
    *, source_root: Path, destination: Path, eval_id: str, arm: str, result_key: str,
    locked_ids: tuple[str, ...], scorer: str | None,
) -> tuple[Candidate, dict[str, Any], tuple[str, ...]]:
    base = discover_base(source_root, eval_id, arm, result_key)
    relative = base.relative_to(source_root)
    source_files = [base, *shard_paths(base)]
    locked = set(locked_ids)
    selected_rows: list[dict[str, Any]] = []
    dropped_foreign = 0
    dropped_unfinished: list[str] = []
    stripped_inline = 0
    artifacts: list[dict[str, Any]] = []
    seen_rids: set[str] = set()
    base_header: dict[str, Any] | None = None

    for source in source_files:
        header, rows = read_rowlog(source)
        if header.get("eval_id") != eval_id or header.get("result_key") != result_key or canonical_arm(header) != arm:
            raise RepairError(f"result header mismatch: {source}")
        if base_header is None:
            base_header = header
        output_rows: list[dict[str, Any]] = []
        for row in rows:
            item_id = row.get("id")
            if item_id not in locked:
                dropped_foreign += 1
                continue
            if row["rid"] in seen_rids:
                raise RepairError(f"duplicate selected rid across shards: {row['rid']}")
            seen_rids.add(row["rid"])
            unfinished = row.get("text") is None or row.get("finish") is None
            if unfinished:
                if row.get("pass") != "first":
                    raise RepairError(f"refusing unfinished non-first row: {source}:{row['rid']}")
                dropped_unfinished.append(str(item_id))
                continue
            output = dict(row)
            if scorer is not None:
                if output.get("score") is not None or output.get("correct") is not None:
                    stripped_inline += 1
                output["score"] = None
                output["correct"] = None
            output_rows.append(output)
            selected_rows.append(output)
        target = destination / relative.parent / source.name
        write_rowlog(target, header, output_rows)
        artifacts.append({"source": str(source), "source_sha256": sha256(source), "path": str(target), "sha256": sha256(target), "rows": len(output_rows)})

    assert base_header is not None
    score_dir = base.parent / f"{base.stem}.scores"
    copied_score: str | None = None
    removed_scores: list[str] = []
    if scorer is None:
        if score_dir.exists():
            removed_scores = [path.name for path in sorted(score_dir.iterdir())]
    else:
        canonical_name = f"{score_file_name(scorer)}.jsonl"
        canonical = score_dir / canonical_name
        if canonical.is_symlink() or not canonical.is_file():
            raise RepairError(f"missing canonical score RowLog: {canonical}")
        for path in sorted(score_dir.iterdir()):
            if path.name != canonical_name:
                removed_scores.append(path.name)
        score_header, score_rows = read_rowlog(canonical)
        if score_header.get("result_key") != result_key:
            raise RepairError(f"score/result key mismatch: {canonical}")
        accepted = {result_identity(row, base) for row in selected_rows}
        filtered: list[dict[str, Any]] = []
        for row in score_rows:
            rid = row.get("rid")
            if rid in accepted:
                filtered.append(row)
            elif row.get("id") in locked and row.get("id") not in dropped_unfinished:
                raise RepairError(f"canonical score has unmatched locked result identity: {canonical}:{rid}")
        target = destination / relative.parent / f"{base.stem}.scores" / canonical_name
        write_rowlog(target, score_header, filtered)
        copied_score = str(target)
        artifacts.append({"source": str(canonical), "source_sha256": sha256(canonical), "path": str(target), "sha256": sha256(target), "rows": len(filtered)})

    derived_base = destination / relative
    candidate = Candidate(PROVIDER, destination, derived_base, eval_id, arm, result_key)
    metadata = {
        "eval_id": eval_id,
        "arm": arm,
        "result_key": result_key,
        "source_root": str(source_root),
        "source_base": str(base),
        "derived_base": str(derived_base),
        "dropped_foreign_rows": dropped_foreign,
        "dropped_unfinished_ids": list(dict.fromkeys(dropped_unfinished)),
        "stripped_inline_score_rows": stripped_inline,
        "removed_score_artifacts": removed_scores,
        "canonical_score": copied_score,
        "artifacts": artifacts,
    }
    missing = tuple(item_id for item_id in locked_ids if item_id in set(dropped_unfinished))
    return candidate, metadata, missing


def guarded_command(cell: Mapping[str, Any], item_lock: Path) -> str:
    args = [
        "python", "-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery",
        "--pipeline", PIPELINE, "--step-key", f"eval-qwen3.5-4b__qwen3.8-27b/{cell['arm']}/{cell['eval_id']}/full",
        "--item-lock", str(item_lock.resolve()), "--result", str(cell["derived_base"]),
        "--explicit-missing-only", "--plan-output", str(cell["plan_output"]),
    ]
    for item_id in cell["missing_ids"]:
        args.extend(("--missing-id", str(item_id)))
    quoted = " ".join(json.dumps(arg) for arg in args)
    return f"test \"${{QWEN38_COORDINATOR_APPROVED:-}}\" = 1 && {quoted}"


def repair(*, spec_path: Path, item_lock: Path, destination: Path) -> dict[str, Any]:
    if destination.exists() or destination.is_symlink():
        raise RepairError(f"destination already exists: {destination}")
    locked = load_lock(item_lock)
    scorers = scorer_names()
    entries = load_spec(spec_path)
    staging = destination.parent / f".{destination.name}.repairing-{os.getpid()}"
    if staging.exists() or staging.is_symlink():
        raise RepairError(f"staging path already exists: {staging}")
    cells: list[dict[str, Any]] = []
    retry_cells: list[dict[str, Any]] = []
    overlay_cells: list[dict[str, str]] = []
    try:
        staging.mkdir(parents=True)
        for entry in entries:
            eval_id, arm, result_key = entry["eval_id"], entry["arm"], entry["result_key"]
            candidate, metadata, missing = derive_cell(
                source_root=Path(entry["root"]).resolve(), destination=staging, eval_id=eval_id,
                arm=arm, result_key=result_key, locked_ids=locked[eval_id], scorer=scorers[eval_id],
            )
            final_base = destination / candidate.base.relative_to(staging)
            metadata["derived_base"] = str(final_base)
            for artifact in metadata["artifacts"]:
                artifact["path"] = str(destination / Path(str(artifact["path"])).relative_to(staging))
            if metadata["canonical_score"] is not None:
                metadata["canonical_score"] = str(destination / Path(str(metadata["canonical_score"])).relative_to(staging))
            try:
                audited = audit_cell(candidate, locked[eval_id], scorers[eval_id])
                metadata["audit"] = audited
                metadata["status"] = "ok"
            except AuditError as exc:
                metadata["status"] = "retry_required"
                metadata["audit_error"] = str(exc)
                if not missing:
                    raise RepairError(f"derived cell failed without explicit unfinished IDs: {eval_id}: {exc}") from exc
                plan_output = destination / "retry-plans" / f"{eval_id.replace('/', '_').replace('@', '_')}.json"
                retry = {
                    "eval_id": eval_id, "arm": arm, "result_key": result_key,
                    "derived_base": str(final_base), "missing_ids": list(missing),
                    "missing_count": len(missing), "plan_output": str(plan_output),
                }
                retry["guarded_plan_command"] = guarded_command(retry, item_lock)
                retry["guarded_execute_template"] = (
                    "# After coordinator approval, run the guarded plan command, inspect its checksum-pinned plan, "
                    "then add --execute --chunk <N> --shard <I> --n-shards <N> under the same approval guard."
                )
                retry_cells.append(retry)
            cells.append(metadata)
            overlay_cells.append({
                "provider": PROVIDER, "mode": "exact", "eval_id": eval_id, "arm": arm,
                "root": str(destination.resolve()), "result_key": result_key,
            })

        retry_manifest = {
            "format": RETRY_FORMAT, "item_lock": str(item_lock.resolve()),
            "item_lock_sha256": sha256(item_lock), "cell_count": len(retry_cells),
            "missing_id_count": sum(cell["missing_count"] for cell in retry_cells), "cells": retry_cells,
        }
        (staging / "retry-manifest.json").write_text(json.dumps(retry_manifest, indent=2, sort_keys=True) + "\n")
        manifest = {
            "format": FORMAT, "source_spec": str(spec_path.resolve()), "source_spec_sha256": sha256(spec_path),
            "item_lock": str(item_lock.resolve()), "item_lock_sha256": sha256(item_lock),
            "cell_count": len(cells), "passed_cell_count": sum(cell["status"] == "ok" for cell in cells),
            "retry_cell_count": len(retry_cells), "cells": cells,
        }
        (staging / "repair-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if not retry_cells:
            spec = {"format": SPEC_FORMAT, "cells": overlay_cells}
            (staging / "preliminary-overlay-spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
        checksum_paths = sorted(path for path in staging.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
        with (staging / "SHA256SUMS").open("x") as stream:
            for path in checksum_paths:
                stream.write(f"{sha256(path)}  {path.relative_to(staging)}\n")
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return json.loads((destination / "repair-manifest.json").read_text())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = repair(spec_path=args.spec, item_lock=args.item_lock, destination=args.destination)
    except (RepairError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({
        "destination": str(args.destination), "cells": manifest["cell_count"],
        "passed": manifest["passed_cell_count"], "retry_cells": manifest["retry_cell_count"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
