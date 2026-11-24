#!/usr/bin/env python3
"""Inventory local Qwen3.8 RowLogs and compute a lock-exact best-arm score envelope.

This tool is deliberately read-only. It scans explicitly supplied KVT roots, applies the
canonical result retry merge and score-sidecar join, retains every path as provenance,
and compares each evaluation's best observed arm with the frozen strict competitor target.
Incomplete cells are reported but never promoted to complete evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from kvt.analysis.results import merge_retry, read_result, read_scores
from kvt.config.load import load_evals
from kvt.scoring.base import score_file_name
from kvt.scoring.common import text_sha

HERE = Path(__file__).resolve().parent
DEFAULT_LOCK = HERE.parent / "frozen_scoring_parity_20261122" / "item-lock.json"
DEFAULT_TARGETS = HERE / "qwen38_competitor_targets_frozen_20261122.json"
FORMAT = "qwen38-local-arm-envelope-v1"
EVAL_VIEWS = {"parity_math200@off": "parity_math500@off"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except Exception:  # noqa: BLE001 - malformed evidence is classified below
        return None
    return number if number.is_finite() else None


def _value(row: Any, scores: Mapping[str, Mapping[str, object]] | None) -> Decimal | None:
    if scores is None:
        if row.score is not None:
            return _decimal(row.score)
        return None if row.correct is None else Decimal(int(bool(row.correct)))
    if row.text is None:
        return None
    scored = scores.get(f"{row.id}|{row.pass_}|{text_sha(row.text)}")
    if scored is None:
        return None
    if scored.get("score") is not None:
        return _decimal(scored["score"])
    correct = scored.get("correct")
    return None if correct is None else Decimal(int(bool(correct)))


def _base_paths(root: Path) -> list[Path]:
    results = root / "results"
    if not results.is_dir():
        return []
    return [p for p in sorted(results.glob("**/*.jsonl"))
            if not any(part.endswith(".scores") for part in p.parts)
            and ".shard" not in p.name and not p.name.startswith("._")]


def _artifact_paths(base: Path) -> list[Path]:
    stem = base.name.removesuffix(".jsonl")
    return [base, *sorted(base.parent.glob(f"{stem}.shard*.jsonl"))]


def analyze(roots: Sequence[Path], lock_path: Path = DEFAULT_LOCK,
            targets_path: Path = DEFAULT_TARGETS) -> dict[str, Any]:
    lock = json.loads(lock_path.read_text())
    targets_doc = json.loads(targets_path.read_text())
    locked = lock["evals"]
    targets = targets_doc["targets"]
    specs = load_evals().evals
    wanted_physical: dict[str, list[str]] = defaultdict(list)
    for eval_id in locked:
        wanted_physical[EVAL_VIEWS.get(eval_id, eval_id)].append(eval_id)

    candidates: list[dict[str, Any]] = []
    incompatible: list[dict[str, Any]] = []
    for root in sorted({p.resolve() for p in roots}, key=str):
        for base in _base_paths(root):
            relative = base.relative_to(root).as_posix()
            try:
                header, raw = read_result(base)
                physical = str(header.get("eval_id", ""))
                if physical not in wanted_physical:
                    continue
                if header.get("result_key") != base.stem:
                    raise ValueError("result_key does not match base filename")
                merged, _first, retry_pending = merge_retry(raw)
                arm = str(header.get("arm_label", ""))
                if not arm:
                    raise ValueError("missing arm_label")
                for eval_id in wanted_physical[physical]:
                    ids = [item["id"] for item in locked[eval_id]["items"]]
                    present = [item_id for item_id in ids if item_id in merged]
                    if not present:
                        continue
                    spec = specs[eval_id]
                    score_path = None
                    score_header: Mapping[str, Any] = {}
                    scores: Mapping[str, Mapping[str, object]] | None = None
                    if spec.scorer:
                        score_path = base.parent / f"{base.stem}.scores" / f"{score_file_name(spec.scorer)}.jsonl"
                        score_header, scores = read_scores(score_path)
                        if not score_header:
                            scores = {}
                        elif score_header.get("result_key") != header.get("result_key"):
                            raise ValueError(f"score/result key mismatch: {score_path}")
                    values = {item_id: value for item_id in ids
                              if (row := merged.get(item_id)) is not None
                              and (value := _value(row, scores)) is not None}
                    scored = len(values)
                    total = len(ids)
                    score = sum(values.values(), Decimal(0)) / scored if scored else None
                    artifacts = _artifact_paths(base)
                    if score_path is not None and score_path.is_file():
                        artifacts.append(score_path)
                    candidates.append({
                        "eval_id": eval_id, "physical_eval_id": physical, "arm": arm,
                        "root": str(root), "path": relative, "result_key": header["result_key"],
                        "score": format(score, "f") if score is not None else None,
                        "scored": scored, "total": total, "complete": scored == total,
                        "present": len(present), "retry_pending": len(set(ids) & retry_pending),
                        "score_rowlog": str(score_path.relative_to(root)) if score_path and score_path.is_file() else None,
                        "artifact_sha256": [{"path": str(p.relative_to(root)), "sha256": sha256(p)} for p in artifacts],
                    })
            except Exception as exc:  # noqa: BLE001 - inventory must classify bad local evidence
                incompatible.append({"root": str(root), "path": relative,
                                     "reason": f"{type(exc).__name__}: {exc}"})

    evaluations = []
    for eval_id in targets:
        rows = [row for row in candidates if row["eval_id"] == eval_id]
        complete = [row for row in rows if row["complete"]]
        pool = complete or [row for row in rows if row["score"] is not None]
        best = max(pool, key=lambda r: (Decimal(r["score"]), r["scored"], r["arm"], r["root"], r["path"])) if pool else None
        target = Decimal(str(targets[eval_id]["score"]))
        source = Decimal(best["score"]) if best else None
        strict = bool(best and best["complete"] and source is not None and source > target)
        evaluations.append({
            "eval_id": eval_id, "benchmark": targets[eval_id]["benchmark"],
            "candidate_count": len(rows), "complete_candidate_count": len(complete),
            "best": best, "target": format(target, "f"),
            "delta": format(source - target, "f") if source is not None else None,
            "strict_competitor_status": "pass" if strict else ("incomplete" if best and not best["complete"] else "fail"),
        })
    return {
        "format": FORMAT,
        "item_lock": {"path": str(lock_path.resolve()), "sha256": sha256(lock_path)},
        "targets": {"path": str(targets_path.resolve()), "sha256": sha256(targets_path),
                    "strictly_beat": targets_doc.get("strictly_beat") is True},
        "roots": [str(p.resolve()) for p in sorted(set(roots), key=str)],
        "inventory": {"compatible_candidates": len(candidates), "incompatible_rowlogs": len(incompatible)},
        "evaluations": evaluations, "candidates": candidates, "incompatible": incompatible,
    }


def render(report: Mapping[str, Any]) -> str:
    lines = ["eval_id\tstatus\tscored\tscore\ttarget\tdelta\tarm\tpath"]
    for row in report["evaluations"]:
        best = row["best"]
        if best:
            scored = f"{best['scored']}/{best['total']}"
            fields = (row["eval_id"], row["strict_competitor_status"], scored, best["score"], row["target"],
                      row["delta"], best["arm"], f"{best['root']}/{best['path']}")
        else:
            fields = (row["eval_id"], "missing", "0/0", "", row["target"], "", "", "")
        lines.append("\t".join(fields))
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="local KVT roots containing results/")
    parser.add_argument("--item-lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args(argv)
    report = analyze(args.roots, args.item_lock, args.targets)
    print(render(report), end="")
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
