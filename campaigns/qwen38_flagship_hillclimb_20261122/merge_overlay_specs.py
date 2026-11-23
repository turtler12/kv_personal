#!/usr/bin/env python3
"""Merge the fixed preliminary exact and high-context shard overlay specs.

This tool is intentionally campaign-specific and fail-closed. It accepts exactly the
10 preliminary RunPod exact BCB cells and the six high-context shard cells emitted
by prepare_high_context_scoring, then writes one canonical 16-cell overlay spec.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import (
    BCB_MAPPED_ARM,
    requested_cells,
)
from campaigns.qwen38_flagship_hillclimb_20261122.prepare_high_context_scoring import (
    CELLS as HIGH_CONTEXT_CELLS,
)

FORMAT = "qwen38-provider-overlay-spec-v1"
PROVIDER = "runpod"
ENTRY_FIELDS = frozenset({"provider", "mode", "eval_id", "arm", "root", "result_key"})
RESULT_KEY_RE = re.compile(r"[0-9a-f]{16}")

PRELIMINARY_EXACT_EVALS = (
    "parity_mbpp257@off",
    "parity_humaneval164@off",
    "parity_bcb100@off",
    "parity_math500@off",
    "parity_arc_chat@off",
    "parity_contractnli300@off",
    "parity_longhealth200@off",
    "parity_bamboo84@off",
    "parity_locomo200@off",
    "parity_quality200@off",
)
PRELIMINARY_IDENTITIES = tuple((eval_id, BCB_MAPPED_ARM) for eval_id in PRELIMINARY_EXACT_EVALS)
HIGH_CONTEXT_IDENTITIES = tuple((eval_id, arm) for eval_id, arm, _key, _scorer, _lane in HIGH_CONTEXT_CELLS)
HIGH_CONTEXT_RESULT_KEYS = {
    (eval_id, arm): result_key for eval_id, arm, result_key, _scorer, _lane in HIGH_CONTEXT_CELLS
}
EXPECTED_IDENTITIES = PRELIMINARY_IDENTITIES + HIGH_CONTEXT_IDENTITIES


class MergeError(ValueError):
    """Raised when overlay inputs do not match the exact campaign composition."""


def _load(path: Path, *, label: str) -> list[Mapping[str, object]]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MergeError(f"cannot read {label} overlay spec {path}: {exc}") from exc
    if not isinstance(value, Mapping) or set(value) != {"format", "cells"}:
        raise MergeError(f"{label} overlay spec must contain exactly format and cells")
    if value.get("format") != FORMAT:
        raise MergeError(f"{label} overlay spec must have format {FORMAT!r}")
    cells = value.get("cells")
    if not isinstance(cells, list) or any(not isinstance(cell, Mapping) for cell in cells):
        raise MergeError(f"{label} overlay spec has malformed cells")
    return cells


def _normalized_absolute_root(value: object, *, label: str, identity: tuple[str, str]) -> str:
    if not isinstance(value, str) or not value:
        raise MergeError(f"{label} overlay has invalid root for {identity[0]} {identity[1]}")
    root = Path(value)
    normalized = os.path.normpath(value)
    if not root.is_absolute() or value != normalized or value == os.sep:
        raise MergeError(
            f"{label} overlay root must be an absolute normalized non-root path for "
            f"{identity[0]} {identity[1]}: {value!r}"
        )
    return value


def _validate_entries(
    cells: list[Mapping[str, object]],
    *,
    label: str,
    mode: str,
    expected: tuple[tuple[str, str], ...],
    fixed_result_keys: Mapping[tuple[str, str], str] | None = None,
) -> dict[tuple[str, str], dict[str, str]]:
    owned = {(cell.eval_id, cell.arm) for cell in requested_cells() if cell.provider == PROVIDER}
    expected_set = set(expected)
    validated: dict[tuple[str, str], dict[str, str]] = {}
    for entry in cells:
        if set(entry) != ENTRY_FIELDS:
            raise MergeError(f"{label} overlay entry has invalid fields: {sorted(map(str, entry))}")
        provider = entry.get("provider")
        entry_mode = entry.get("mode")
        eval_id = entry.get("eval_id")
        arm = entry.get("arm")
        result_key = entry.get("result_key")
        if provider != PROVIDER:
            raise MergeError(f"{label} overlay provider must be {PROVIDER!r}, got {provider!r}")
        if entry_mode != mode:
            raise MergeError(f"{label} overlay mode must be {mode!r}, got {entry_mode!r}")
        if not isinstance(eval_id, str) or not eval_id or not isinstance(arm, str) or not arm:
            raise MergeError(f"{label} overlay has malformed cell identity: {entry}")
        identity = (eval_id, arm)
        if identity not in owned:
            raise MergeError(f"{label} overlay cell is not owned by {PROVIDER}: {eval_id} {arm}")
        if identity not in expected_set:
            raise MergeError(f"{label} overlay has unexpected cell: {eval_id} {arm}")
        if identity in validated:
            raise MergeError(f"{label} overlay has duplicate cell: {eval_id} {arm}")
        if not isinstance(result_key, str) or RESULT_KEY_RE.fullmatch(result_key) is None:
            raise MergeError(f"{label} overlay has invalid result key for {eval_id} {arm}: {result_key!r}")
        if fixed_result_keys is not None and result_key != fixed_result_keys[identity]:
            raise MergeError(
                f"{label} overlay has wrong result key for {eval_id} {arm}: "
                f"{result_key!r} != {fixed_result_keys[identity]!r}"
            )
        root = _normalized_absolute_root(entry.get("root"), label=label, identity=identity)
        validated[identity] = {
            "provider": PROVIDER,
            "mode": mode,
            "eval_id": eval_id,
            "arm": arm,
            "root": root,
            "result_key": result_key,
        }
    missing = [identity for identity in expected if identity not in validated]
    if missing or len(validated) != len(expected):
        rendered = ", ".join(f"{eval_id} {arm}" for eval_id, arm in missing) or "none"
        raise MergeError(
            f"{label} overlay must contain exactly {len(expected)} intended cells; missing: {rendered}"
        )
    return validated


def merge_specs(*, preliminary_exact_spec: Path, high_context_shard_spec: Path) -> dict[str, Any]:
    """Validate and return the canonical exact 16-cell production overlay spec."""
    preliminary = _validate_entries(
        _load(preliminary_exact_spec, label="preliminary exact"),
        label="preliminary exact",
        mode="exact",
        expected=PRELIMINARY_IDENTITIES,
    )
    high_context = _validate_entries(
        _load(high_context_shard_spec, label="high-context shard"),
        label="high-context shard",
        mode="shard",
        expected=HIGH_CONTEXT_IDENTITIES,
        fixed_result_keys=HIGH_CONTEXT_RESULT_KEYS,
    )
    overlap = set(preliminary) & set(high_context)
    if overlap:
        eval_id, arm = sorted(overlap)[0]
        raise MergeError(f"overlay inputs conflict on cell identity: {eval_id} {arm}")
    combined = {**preliminary, **high_context}
    if set(combined) != set(EXPECTED_IDENTITIES) or len(combined) != 16:
        raise MergeError("merged overlay is not the exact intended 16-cell composition")
    return {"format": FORMAT, "cells": [combined[identity] for identity in EXPECTED_IDENTITIES]}


def write_spec(spec: Mapping[str, object], output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise MergeError(f"output must not exist: {output}")
    if not output.parent.is_dir():
        raise MergeError(f"output parent must already exist: {output.parent}")
    output.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preliminary-exact-spec", type=Path, required=True)
    parser.add_argument("--high-context-shard-spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        spec = merge_specs(
            preliminary_exact_spec=args.preliminary_exact_spec,
            high_context_shard_spec=args.high_context_shard_spec,
        )
        write_spec(spec, args.output)
    except (MergeError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({"cells": len(spec["cells"]), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
