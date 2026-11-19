"""Combine blinded Propaganda Q38 judge shards and emit the canonical four-arm summary."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from kvt.scoring.propaganda_value import ARMS, summarize
from kvt.store.rowlog import read_union


def load_scores(paths: Sequence[Path]) -> list[Mapping[str, Any]]:
    """Load scored judge rows from one arm, rejecting missing scores and duplicate item ids."""
    _, rows = read_union(paths)
    scores: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for row in rows.values():
        score = row.get("score")
        if not isinstance(score, Mapping):
            raise ValueError(f"judge row {row.get('rid')!r} has no score object")
        item_id = str(score.get("id"))
        if item_id in seen:
            raise ValueError(f"duplicate scored item id {item_id!r}")
        seen.add(item_id)
        scores.append(score)
    return scores


def build_summary(arm_paths: Mapping[str, Sequence[Path]]) -> dict[str, Any]:
    """Load exactly the four canonical arms and return aggregate and paired metrics."""
    missing = set(ARMS) - arm_paths.keys()
    extra = arm_paths.keys() - set(ARMS)
    if missing or extra:
        raise ValueError(f"arm mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    return summarize({arm: load_scores(arm_paths[arm]) for arm in ARMS})


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize four-arm Propaganda Q38 judge outputs")
    for arm in ARMS:
        parser.add_argument(f"--{arm.replace('_', '-')}", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    arm_paths = {arm: getattr(args, arm) for arm in ARMS}
    summary = build_summary(arm_paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["overall"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
