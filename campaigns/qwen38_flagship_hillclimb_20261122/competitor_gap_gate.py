#!/usr/bin/env python3
"""Fail closed until a final source-model scorecard beats every frozen target.

The scorecard contract is intentionally small and stable::

    {"format": "qwen38-source-scorecard-v1", "scores": {
      "parity_mbpp257@off": {"score": "0.83"}, ...
    }}

A score value may also be a JSON number or decimal string directly. Decimal strings are
recommended because the gate performs exact base-10 comparisons and prints exact gaps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

TARGET_FORMAT = "qwen38-competitor-targets-v1"
SCORECARD_FORMAT = "qwen38-source-scorecard-v1"
ROUTING_PROVENANCE_FORMAT = "qwen38-benchmark-routing-provenance-v1"
DEFAULT_TARGETS = Path(__file__).with_name("qwen38_competitor_targets_frozen_20261122.json")
DEFAULT_TARGETS_SHA256 = "8d77ee6ee882593646a7a4b6d351d2e6a5835aceda846d067fd5efd7d5907f3c"


class GateError(ValueError):
    """The target or scorecard artifact is malformed or unsafe to compare."""


@dataclass(frozen=True)
class Gap:
    eval_id: str
    benchmark: str
    source: Decimal | None
    target: Decimal

    @property
    def passed(self) -> bool:
        return self.source is not None and self.source > self.target

    @property
    def delta(self) -> Decimal | None:
        return None if self.source is None else self.source - self.target

    @property
    def deficit(self) -> Decimal | None:
        return None if self.source is None else max(self.target - self.source, Decimal(0))


def _load_object(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise GateError(f"{label} must be a regular non-symlink file: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise GateError(f"{label} must be a JSON object: {path}")
    return value


def _decimal(value: Any, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise GateError(f"{where} must be a finite decimal string or JSON number")
    if isinstance(value, float) and not math.isfinite(value):
        raise GateError(f"{where} must be finite")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise GateError(f"{where} is not a decimal: {value!r}") from exc
    if not number.is_finite():
        raise GateError(f"{where} must be finite")
    return number


def _score(entry: Any, where: str) -> Decimal:
    if isinstance(entry, Mapping):
        if "score" not in entry:
            raise GateError(f"{where} object is missing score")
        return _decimal(entry["score"], f"{where}.score")
    return _decimal(entry, where)


def verify_routing_provenance(scorecard_path: Path, provenance_path: Path) -> None:
    """Require provenance to bind exactly to this scorecard and benchmark set."""
    provenance = _load_object(provenance_path, "routing provenance")
    if provenance.get("format") != ROUTING_PROVENANCE_FORMAT:
        raise GateError(f"routing provenance format must be {ROUTING_PROVENANCE_FORMAT}")
    expected = provenance.get("scorecard_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise GateError("routing provenance scorecard_sha256 must be a SHA-256")
    try:
        actual = hashlib.sha256(scorecard_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise GateError(f"cannot hash scorecard {scorecard_path}: {exc}") from exc
    if actual != expected:
        raise GateError("routing provenance scorecard checksum mismatch")
    routes = provenance.get("routes")
    if not isinstance(routes, list) or any(not isinstance(route, Mapping) for route in routes):
        raise GateError("routing provenance routes must be an array of objects")
    route_ids = [route.get("eval_id") for route in routes]
    scorecard = _load_object(scorecard_path, "scorecard")
    scores = scorecard.get("scores")
    if (not isinstance(scores, Mapping) or len(route_ids) != len(scores)
            or len(set(route_ids)) != len(route_ids) or set(route_ids) != set(scores)):
        raise GateError("routing provenance must contain exactly one route per scorecard benchmark")


def compare(scorecard_path: Path, targets_path: Path = DEFAULT_TARGETS,
            provenance_path: Path | None = None) -> tuple[Gap, ...]:
    """Return canonical target-ordered comparisons, rejecting ambiguous input."""
    if provenance_path is not None:
        verify_routing_provenance(scorecard_path, provenance_path)
    if targets_path == DEFAULT_TARGETS:
        try:
            digest = hashlib.sha256(targets_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise GateError(f"cannot read frozen targets {targets_path}: {exc}") from exc
        if digest != DEFAULT_TARGETS_SHA256:
            raise GateError("frozen competitor target artifact checksum mismatch")
    targets_doc = _load_object(targets_path, "targets")
    if targets_doc.get("format") != TARGET_FORMAT or targets_doc.get("strictly_beat") is not True:
        raise GateError(f"targets must use {TARGET_FORMAT} with strictly_beat=true")
    targets = targets_doc.get("targets")
    if not isinstance(targets, Mapping) or not targets:
        raise GateError("targets.targets must be a non-empty object")

    scorecard = _load_object(scorecard_path, "scorecard")
    if scorecard.get("format") != SCORECARD_FORMAT:
        raise GateError(f"scorecard format must be {SCORECARD_FORMAT}")
    scores = scorecard.get("scores")
    if not isinstance(scores, Mapping):
        raise GateError("scorecard.scores must be an object")
    extras = sorted(set(scores) - set(targets))
    if extras:
        raise GateError(f"scorecard contains unknown benchmark ids: {', '.join(extras)}")

    gaps: list[Gap] = []
    for eval_id, target_entry in targets.items():
        if not isinstance(eval_id, str) or not eval_id:
            raise GateError("target benchmark ids must be non-empty strings")
        if not isinstance(target_entry, Mapping):
            raise GateError(f"targets.targets.{eval_id} must be an object")
        benchmark = target_entry.get("benchmark")
        if not isinstance(benchmark, str) or not benchmark:
            raise GateError(f"targets.targets.{eval_id}.benchmark must be a non-empty string")
        target = _score(target_entry, f"targets.targets.{eval_id}")
        source = _score(scores[eval_id], f"scorecard.scores.{eval_id}") if eval_id in scores else None
        gaps.append(Gap(eval_id, benchmark, source, target))
    return tuple(gaps)


def _text(number: Decimal | None) -> str:
    if number is None:
        return "MISSING"
    return format(number, "f")


def render(gaps: Sequence[Gap]) -> str:
    """Render deterministic, machine-greppable exact gap output."""
    lines = ["status\teval_id\tbenchmark\tsource\ttarget\tdelta\tdeficit"]
    for gap in gaps:
        status = "PASS" if gap.passed else "FAIL"
        lines.append("\t".join((status, gap.eval_id, gap.benchmark, _text(gap.source), _text(gap.target),
                                _text(gap.delta), _text(gap.deficit))))
    passed = sum(gap.passed for gap in gaps)
    lines.append(f"SUMMARY\t{passed}/{len(gaps)} targets strictly beaten\tstatus={'PASS' if passed == len(gaps) else 'FAIL'}")
    return "\n".join(lines) + "\n"


def report(gaps: Sequence[Gap]) -> dict[str, Any]:
    """Return a stable JSON report suitable for CI artifacts."""
    passed = sum(gap.passed for gap in gaps)
    return {
        "format": "qwen38-competitor-gap-report-v1",
        "status": "pass" if passed == len(gaps) else "fail",
        "passed": passed,
        "required": len(gaps),
        "gaps": [
            {
                "eval_id": gap.eval_id,
                "benchmark": gap.benchmark,
                "status": "pass" if gap.passed else "fail",
                "source": _text(gap.source) if gap.source is not None else None,
                "target": _text(gap.target),
                "delta": _text(gap.delta) if gap.delta is not None else None,
                "deficit": _text(gap.deficit) if gap.deficit is not None else None,
            }
            for gap in gaps
        ],
    }


def main(argv: Sequence[str] | None = None, *, targets_path: Path = DEFAULT_TARGETS) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path, help="final qwen38-source-scorecard-v1 JSON")
    parser.add_argument("--json-output", type=Path, help="write a deterministic JSON report")
    parser.add_argument("--routing-provenance", type=Path,
                        help="require checksum-bound benchmark routing provenance")
    args = parser.parse_args(argv)
    try:
        gaps = compare(args.scorecard, targets_path, args.routing_provenance)
        sys.stdout.write(render(gaps))
        if args.json_output:
            if args.json_output.exists() or args.json_output.is_symlink():
                raise GateError(f"refusing to replace JSON report: {args.json_output}")
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(json.dumps(report(gaps), indent=2) + "\n")
    except GateError as exc:
        print(f"competitor-gap gate error: {exc}", file=sys.stderr)
        return 2
    return 0 if all(gap.passed for gap in gaps) else 1


if __name__ == "__main__":
    raise SystemExit(main())
