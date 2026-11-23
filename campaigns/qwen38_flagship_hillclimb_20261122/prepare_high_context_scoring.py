#!/usr/bin/env python3
"""Prepare, but never execute, final high-context overlay and exact-scoring commands.

The preparer is intentionally fail-closed: it accepts exactly the six campaign cells,
requires their canonical schema-v2 lock entries and result identities, verifies that
all preserved/recovery RowLogs are regular and complete files, and writes only a new
plan directory. It does not materialize an overlay or invoke a scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kvt.store.rowlog import RowLogError, read_rowlog, read_with_shards

FORMAT = "qwen38-high-context-scoring-plan-v1"
OVERLAY_FORMAT = "qwen38-provider-overlay-spec-v1"
PIPELINE = "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-20261122.toml"

CELLS = (
    ("parity_mrcr200@off", "map:sup1k_s2_tok", "69043c6c6be037fd", "mrcr@v1", "a"),
    ("parity_mrcr200@off", "map:task_deveval_qwen38_frozen", "363e78dd8e7b0361", "mrcr@v1", "a"),
    ("parity_mrcr200@off", "map:task_bcb_t1024_qwen38_frozen", "1762289dedf75aa0", "mrcr@v1", "a"),
    ("parity_mrcr200@off", "native:receiver", "5513c3da75df92dd", "mrcr@v1", "c"),
    ("parity_longbench2_200@off", "map:sup1k_s2_tok", "640dc53e1d51a76b", "letter@v1", "b"),
    ("parity_longbench2_200@off", "map:task_deveval_qwen38_frozen", "65bbdeca3de943e1", "letter@v1", "b"),
)


class PreparationError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _result_relative(eval_id: str, arm: str, result_key: str) -> Path:
    if arm == "native:receiver":
        middle = Path("native/qwen3.8-27b")
    else:
        middle = Path("mapped/qwen3.5-4b__qwen3.8-27b")
    return Path("results") / eval_id / middle / f"{result_key}.jsonl"


def _eval_key(eval_id: str, arm: str) -> str:
    if arm == "native:receiver":
        return f"native-qwen3.8-27b/hf/native/{eval_id}/eval/full"
    return f"eval-qwen3.5-4b__qwen3.8-27b/{arm}/{eval_id}/full"


def _score_key(eval_id: str, arm: str, scorer: str) -> str:
    return f"score-{scorer.split('@', 1)[0]}/{_eval_key(eval_id, arm)}"


def _load_lock(path: Path) -> tuple[str, dict[str, tuple[str, ...]]]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f"cannot read item lock {path}: {exc}") from exc
    if not isinstance(value, Mapping) or value.get("schema_version") != 2:
        raise PreparationError("high-context scoring requires the exact schema-v2 item lock")
    evals = value.get("evals")
    if not isinstance(evals, Mapping):
        raise PreparationError("schema-v2 item lock has no eval mapping")
    locked: dict[str, tuple[str, ...]] = {}
    for eval_id in ("parity_mrcr200@off", "parity_longbench2_200@off"):
        entry = evals.get(eval_id)
        rows = entry.get("items") if isinstance(entry, Mapping) else None
        if not isinstance(rows, list) or not rows:
            raise PreparationError(f"item lock has no rows for {eval_id}")
        ids = tuple(row.get("id") if isinstance(row, Mapping) else None for row in rows)
        if any(not isinstance(item_id, str) or not item_id for item_id in ids):
            raise PreparationError(f"item lock has malformed IDs for {eval_id}")
        if len(set(ids)) != len(ids) or entry.get("n") != len(ids):
            raise PreparationError(f"item lock IDs/count are not exact for {eval_id}")
        locked[eval_id] = ids  # type: ignore[assignment]
    return _sha256(path), locked


def _regular_tree(root: Path, label: str) -> Path:
    root = root.resolve()
    results = root / "results"
    if results.is_symlink() or not results.is_dir():
        raise PreparationError(f"{label} has no regular results directory: {root}")
    for directory, dirnames, filenames in os.walk(results, followlinks=False):
        parent = Path(directory)
        for name in (*dirnames, *filenames):
            if (parent / name).is_symlink():
                raise PreparationError(f"refusing symlink in {label}: {parent / name}")
    return root


def _validate_cell(root: Path, relative: Path, eval_id: str, result_key: str, locked_ids: tuple[str, ...]) -> None:
    base = root / relative
    if not base.is_file() or base.is_symlink():
        raise PreparationError(f"missing canonical result RowLog: {base}")
    if not base.read_bytes().endswith(b"\n"):
        raise PreparationError(f"torn canonical result RowLog: {base}")
    try:
        header, rows = read_with_shards(base)
    except (OSError, RowLogError) as exc:
        raise PreparationError(str(exc)) from exc
    if header.get("eval_id") != eval_id or header.get("result_key") != result_key:
        raise PreparationError(f"canonical identity mismatch: {base}")
    locked = set(locked_ids)
    ids = {row.get("id") for row in rows.values()}
    if not ids <= locked:
        raise PreparationError(f"result contains IDs outside schema-v2 lock: {base}")
    for shard in sorted(base.parent.glob(f"{base.stem}.shard*.jsonl")):
        if not shard.read_bytes().endswith(b"\n"):
            raise PreparationError(f"torn result shard: {shard}")
        shard_header, _ = read_rowlog(shard)
        if shard_header.get("result_key") != result_key or shard_header.get("eval_id") != eval_id:
            raise PreparationError(f"shard identity mismatch: {shard}")


def build_plan(*, item_lock: Path, preserved_root: Path, recovery_roots: Mapping[str, Path], destination: Path) -> dict[str, Any]:
    lock_sha, locked = _load_lock(item_lock)
    preserved = _regular_tree(preserved_root, "preserved root")
    roots = {name: _regular_tree(root, f"recovery {name}") for name, root in recovery_roots.items()}
    if set(roots) != {"a", "b", "c"}:
        raise PreparationError("recovery roots must be exactly a, b, and c")
    destination = destination.resolve()
    if destination.exists():
        raise PreparationError(f"destination must not exist: {destination}")

    cells = []
    overlays = []
    for eval_id, arm, result_key, scorer, lane in CELLS:
        relative = _result_relative(eval_id, arm, result_key)
        _validate_cell(preserved, relative, eval_id, result_key, locked[eval_id])
        _validate_cell(roots[lane], relative, eval_id, result_key, locked[eval_id])
        cells.append({
            "eval_id": eval_id, "arm": arm, "result_key": result_key, "scorer": scorer,
            "pipeline": PIPELINE, "score_key": _score_key(eval_id, arm, scorer),
            "canonical_result_relative": relative.as_posix(), "recovery_lane": lane,
            "locked_id_count": len(locked[eval_id]),
        })
        overlays.append({
            "provider": "runpod", "mode": "shard", "eval_id": eval_id, "arm": arm,
            "root": str(roots[lane]), "result_key": result_key,
        })
    return {
        "format": FORMAT, "schema_version": 1, "item_lock": str(item_lock.resolve()),
        "item_lock_sha256": lock_sha, "preserved_root": str(preserved),
        "destination": str(destination), "cells": cells,
        "overlay_spec": {"format": OVERLAY_FORMAT, "cells": overlays},
    }


def _q(value: object) -> str:
    return shlex.quote(str(value))


def render_commands(plan: Mapping[str, Any], output_dir: Path) -> str:
    overlay_spec = output_dir / "overlay-spec.json"
    destination = Path(str(plan["destination"]))
    lines = [
        "#!/usr/bin/env bash", "set -euo pipefail", "", "# This script mutates only the new destination.",
        f"test ! -e {_q(destination)}",
        "uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.overlay_provider_results \\",
        f"  --provider runpod --base-root {_q(plan['preserved_root'])} \\",
        f"  --overlay-spec {_q(overlay_spec)} --destination {_q(destination)}", "",
        f"export KVT_DURABLE={_q(destination)}",
    ]
    for cell in plan["cells"]:
        base = destination / str(cell["canonical_result_relative"])
        lines.extend([
            "uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.exact_score_recovery \\",
            f"  --pipeline {_q(cell['pipeline'])} --score-key {_q(cell['score_key'])} \\",
            f"  --item-lock {_q(plan['item_lock'])} --base {_q(base)}", "",
        ])
    lines.extend([
        "# Deterministic post-score preservation inventory.",
        f"(cd {_q(destination)} && find results -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256) > {_q(output_dir / 'scored.sha256')}",
        f"shasum -a 256 {_q(output_dir / 'scored.sha256')} > {_q(output_dir / 'scored.sha256.sha256')}", "",
    ])
    return "\n".join(lines)


def write_plan(plan: Mapping[str, Any], output_dir: Path) -> None:
    if output_dir.exists():
        raise PreparationError(f"output directory must not exist: {output_dir}")
    output_dir.mkdir(parents=True)
    rendered_plan = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    rendered_overlay = json.dumps(plan["overlay_spec"], indent=2, sort_keys=True) + "\n"
    (output_dir / "plan.json").write_text(rendered_plan)
    (output_dir / "overlay-spec.json").write_text(rendered_overlay)
    commands = output_dir / "run-after-exact-shards-complete.sh"
    commands.write_text(render_commands(plan, output_dir))
    commands.chmod(0o755)
    inventory = []
    for path in sorted(output_dir.iterdir(), key=lambda p: p.name):
        inventory.append(f"{_sha256(path)}  {path.name}")
    (output_dir / "prepared.sha256").write_text("\n".join(inventory) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-lock", type=Path, required=True)
    parser.add_argument("--preserved-root", type=Path, required=True)
    parser.add_argument("--recovery-a", type=Path, required=True)
    parser.add_argument("--recovery-b", type=Path, required=True)
    parser.add_argument("--recovery-c", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = build_plan(item_lock=args.item_lock, preserved_root=args.preserved_root,
                          recovery_roots={"a": args.recovery_a, "b": args.recovery_b, "c": args.recovery_c},
                          destination=args.destination)
        write_plan(plan, args.output_dir)
    except (PreparationError, OSError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps({"cells": len(plan["cells"]), "output_dir": str(args.output_dir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
