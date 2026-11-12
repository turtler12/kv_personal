#!/usr/bin/env python3
"""Aggregate expanded API benchmark JSONL into provenance-aware JSON and Markdown."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

FORMAT = "expanded-api-aggregate-v1"
SECRET_KEY = re.compile(r"(?:api[_-]?key|authorization|token|secret|password|cookie)", re.I)
SECRET_TEXT = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+|((?:api[_-]?key|token|secret|password)\s*[:=]\s*)\S+"
)


def clean_text(value: Any, limit: int = 500) -> str | None:
    if value is None:
        return None
    text = str(value).replace("\x00", "�")
    text = SECRET_TEXT.sub(lambda m: (m.group(1) or m.group(2) or "") + "[REDACTED]", text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def safe_url(value: Any) -> str | None:
    if not value:
        return None
    try:
        parts = urlsplit(str(value))
        host = parts.hostname or ""
        if parts.port:
            host += f":{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    except (TypeError, ValueError):
        return clean_text(value)


def scrub(value: Any) -> Any:
    """Recursively remove credential-shaped fields and redact credential-shaped text."""
    if isinstance(value, Mapping):
        return {str(k): "[REDACTED]" if SECRET_KEY.search(str(k)) else scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, tuple):
        return [scrub(v) for v in value]
    return clean_text(value, 2000) if isinstance(value, str) else value


def read_jsonl(paths: Iterable[Path], kind: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for path in paths:
        digest = hashlib.sha256()
        accepted = rejected = 0
        issues: list[dict[str, Any]] = []
        with path.open("rb") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    value = json.loads(raw_line)
                    if not isinstance(value, dict):
                        raise ValueError("JSON value is not an object")
                    value["_source"] = {"kind": kind, "path": str(path), "line": line_no}
                    rows.append(value)
                    accepted += 1
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                    rejected += 1
                    issues.append({"line": line_no, "error": clean_text(exc, 200)})
        sources.append({"kind": kind, "path": str(path), "sha256": digest.hexdigest(),
                        "accepted_rows": accepted, "rejected_rows": rejected, "issues": issues})
    return rows, sources


def classify_provenance(row: Mapping[str, Any]) -> dict[str, Any]:
    model = str(row.get("model") or row.get("served", {}).get("model") or "").lower()
    variant = str(row.get("variant") or row.get("arm") or "").lower()
    provider = str(row.get("provider") or row.get("served", {}).get("provider") or "").lower()
    base = str(row.get("base_url") or "").lower()
    prefill = row.get("prefill") if isinstance(row.get("prefill"), Mapping) else {}
    mapped_marker = prefill.get("mapped") is True
    evidence = {
        "variant": variant or None, "model": model or None, "provider": provider or None,
        "base_url": safe_url(base), "prefill_mapped": mapped_marker,
        "map_digest": clean_text(prefill.get("map_digest"), 100),
    }
    if "qwen" in model:
        if mapped_marker or variant == "mapped" or "prefill" in model:
            identity = "qwen_mapped"
        else:
            identity = "qwen_native"
    elif "glm" in model:
        is_openrouter = "openrouter" in base or provider in {"z-ai", "zai", "openrouter"}
        identity = "glm_openrouter" if is_openrouter else "glm_local_receiver"
    else:
        identity = "unknown"
    return {"identity": identity, "classification_evidence": evidence}


def arm_name(row: Mapping[str, Any], provenance: Mapping[str, Any]) -> str:
    explicit = row.get("arm")
    if explicit:
        return str(explicit)
    variant = str(row.get("variant") or "unspecified")
    model = str(row.get("model") or "unknown-model")
    return f"{provenance['identity']}:{variant}:{model}"


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def result_quality(row: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Rank duplicate runner rows so clean retries replace infrastructure failures."""
    score = finite_number(row.get("score"))
    has_score = score is not None or isinstance(row.get("correct"), bool)
    no_error = not bool(row.get("error"))
    completed = str(row.get("status") or "") in {"scored", "completed"}
    has_response = bool(row.get("finish_reason") or row.get("text"))
    return (int(no_error), int(has_score), int(completed), int(has_response))


def is_retry_source(row: Mapping[str, Any]) -> bool:
    path = str((row.get("_source") or {}).get("path") or "").lower()
    return "retry" in path or "repair" in path


def canonical_index(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[tuple[str, str, str, str], Mapping[str, Any]], list[dict[str, Any]]]:
    index: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    for row in rows:
        key = tuple(str(row.get(k) or "") for k in ("task", "item_id", "variant", "model"))
        if not key[0] or not key[1]:
            continue
        if key in index:
            previous = index[key]
            previous_scored = finite_number(previous.get("score")) is not None or isinstance(previous.get("correct"), bool)
            row_scored = finite_number(row.get("score")) is not None or isinstance(row.get("correct"), bool)
            if row_scored and not previous_scored:
                kept, replaced = row, previous
                index[key] = row
            elif row_scored == previous_scored and is_retry_source(previous) and not is_retry_source(row):
                kept, replaced = row, previous
                index[key] = row
            else:
                kept, replaced = previous, row
            duplicates.append({"key": list(key), "kept": scrub(kept.get("_source")),
                               "replaced": scrub(replaced.get("_source"))})
        else:
            index[key] = row
    return index, duplicates


def aggregate(raw_rows: Sequence[Mapping[str, Any]], score_rows: Sequence[Mapping[str, Any]],
              sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores, score_duplicates = canonical_index(score_rows)
    raw_index: dict[tuple[str, str, str, str, str], Mapping[str, Any]] = {}
    raw_duplicates: list[dict[str, Any]] = []
    for row in raw_rows:
        if row.get("type", "result") != "result" or not row.get("task") or not row.get("item_id"):
            continue
        key = tuple(str(row.get(k) or "") for k in ("task", "item_id", "variant", "model", "arm"))
        previous = raw_index.get(key)
        if previous is not None:
            if (result_quality(row) > result_quality(previous)
                    or (result_quality(row) == result_quality(previous)
                        and is_retry_source(previous) and not is_retry_source(row))):
                kept, replaced = row, previous
                raw_index[key] = row
            else:
                kept, replaced = previous, row
            raw_duplicates.append({"key": list(key), "kept": scrub(kept.get("_source")),
                                   "replaced": scrub(replaced.get("_source")),
                                   "kept_quality": list(result_quality(kept)),
                                   "replaced_quality": list(result_quality(replaced))})
        else:
            raw_index[key] = row
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    item_values: dict[tuple[str, str, str], float] = {}
    provenance_by_arm: dict[str, dict[str, Any]] = {}

    for row in raw_index.values():
        if row.get("type", "result") != "result" or not row.get("task") or not row.get("item_id"):
            continue
        provenance = classify_provenance(row)
        arm = arm_name(row, provenance)
        provenance_by_arm.setdefault(arm, {**provenance, "arm": arm})
        key = tuple(str(row.get(k) or "") for k in ("task", "item_id", "variant", "model"))
        canonical = scores.get(key)
        chosen = canonical if canonical is not None else row
        score = finite_number(chosen.get("score"))
        if score is None and isinstance(chosen.get("correct"), bool):
            score = float(chosen["correct"])
        status = str(row.get("status") or ("scored" if score is not None else "unknown"))
        entry = {"score": score, "correct": chosen.get("correct"), "status": status,
                 "finish_reason": row.get("finish_reason") or row.get("finish"),
                 "error": clean_text(row.get("error")), "blocker": clean_text(row.get("blocker")),
                 "mapped": bool(isinstance(row.get("prefill"), Mapping) and row["prefill"].get("mapped") is True),
                 "map_digest": clean_text((row.get("prefill") or {}).get("map_digest"), 100)
                     if isinstance(row.get("prefill"), Mapping) else None,
                 "score_source": "canonical" if canonical is not None else "runner"}
        groups[(arm, str(row["task"]))].append(entry)
        if score is not None:
            item_values[(arm, str(row["task"]), str(row["item_id"]))] = score

    summaries: list[dict[str, Any]] = []
    for (arm, task), entries in sorted(groups.items()):
        values = [e["score"] for e in entries if e["score"] is not None]
        correct = [e for e in entries if isinstance(e["correct"], bool)]
        errors = Counter(e["error"] for e in entries if e["error"])
        blockers = Counter(e["blocker"] for e in entries if e["blocker"])
        summaries.append({
            "arm": arm, "task": task, "provenance_identity": provenance_by_arm[arm]["identity"],
            "counts": {"rows": len(entries), "scored": len(values), "canonical_scores": sum(e["score_source"] == "canonical" for e in entries),
                       "correct": sum(e["correct"] is True for e in entries), "incorrect": sum(e["correct"] is False for e in entries)},
            "mean_score": sum(values) / len(values) if values else None,
            "accuracy": sum(e["correct"] is True for e in correct) / len(correct) if correct else None,
            "statuses": dict(sorted(Counter(e["status"] for e in entries).items())),
            "finish_reasons": dict(sorted(Counter(str(e["finish_reason"] or "missing") for e in entries).items())),
            "errors": [{"message": msg, "count": count} for msg, count in errors.most_common()],
            "context_blocks": [{"reason": msg, "count": count} for msg, count in blockers.most_common()],
            "mapped_evidence": {"prefill_mapped_true": sum(e["mapped"] for e in entries),
                                "map_digests": dict(sorted(Counter(e["map_digest"] for e in entries if e["map_digest"]).items()))},
        })

    paired: list[dict[str, Any]] = []
    arms_by_task: dict[str, set[str]] = defaultdict(set)
    for arm, task, _item in item_values:
        arms_by_task[task].add(arm)
    for task, arms in sorted(arms_by_task.items()):
        ordered = sorted(arms)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                ids_left = {item for arm, t, item in item_values if arm == left and t == task}
                ids_right = {item for arm, t, item in item_values if arm == right and t == task}
                matched = sorted(ids_left & ids_right)
                deltas = [item_values[(right, task, item)] - item_values[(left, task, item)] for item in matched]
                if deltas:
                    paired.append({"task": task, "left_arm": left, "right_arm": right,
                                   "delta_definition": "right_score - left_score", "matched_items": len(deltas),
                                   "mean_delta": sum(deltas) / len(deltas),
                                   "right_wins": sum(d > 0 for d in deltas), "ties": sum(d == 0 for d in deltas),
                                   "left_wins": sum(d < 0 for d in deltas)})

    return scrub({"format": FORMAT, "generated_at": datetime.now(timezone.utc).isoformat(),
                  "sources": list(sources), "provenance": [provenance_by_arm[k] for k in sorted(provenance_by_arm)],
                  "summary": summaries, "paired_deltas": paired,
                  "diagnostics": {"raw_input_rows": len(raw_rows),
                                  "raw_result_rows": sum(len(v) for v in groups.values()),
                                  "raw_duplicate_keys": raw_duplicates,
                                  "canonical_score_rows": len(score_rows), "canonical_duplicate_keys": score_duplicates}})


def markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Expanded API benchmark aggregate", "", f"Format: `{report['format']}`  ",
             f"Generated: `{report['generated_at']}`", "", "## Sources", ""]
    for src in report["sources"]:
        lines.append(f"- `{src['kind']}` `{src['path']}`: {src['accepted_rows']} accepted, {src['rejected_rows']} rejected, SHA-256 `{src['sha256']}`")
    lines += ["", "## Provenance", ""]
    for p in report["provenance"]:
        e = p["classification_evidence"]
        lines.append(f"- **{p['arm']}**: `{p['identity']}` (variant `{e.get('variant')}`, model `{e.get('model')}`, provider `{e.get('provider')}`, prefill.mapped `{e.get('prefill_mapped')}`)")
    lines += ["", "## Per arm and task", "", "| Arm | Task | Rows | Scored | Accuracy | Mean score | Statuses | Finish reasons | Mapped evidence |", "|---|---|---:|---:|---:|---:|---|---|---|"]
    for s in report["summary"]:
        accuracy = "n/a" if s["accuracy"] is None else f"{s['accuracy']:.4f}"
        mean = "n/a" if s["mean_score"] is None else f"{s['mean_score']:.4f}"
        lines.append(f"| {s['arm']} | {s['task']} | {s['counts']['rows']} | {s['counts']['scored']} | {accuracy} | {mean} | `{json.dumps(s['statuses'], sort_keys=True)}` | `{json.dumps(s['finish_reasons'], sort_keys=True)}` | `{json.dumps(s['mapped_evidence'], sort_keys=True)}` |")
        if s["errors"]:
            lines.append(f"\nErrors for **{s['arm']} / {s['task']}**: " + "; ".join(f"{x['count']}× `{x['message']}`" for x in s["errors"]))
        if s["context_blocks"]:
            lines.append(f"\nContext blocks for **{s['arm']} / {s['task']}**: " + "; ".join(f"{x['count']}× `{x['reason']}`" for x in s["context_blocks"]))
    lines += ["", "## Paired deltas", "", "Delta is right arm score minus left arm score.", "", "| Task | Left | Right | Matched | Mean delta | Left wins | Ties | Right wins |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for p in report["paired_deltas"]:
        lines.append(f"| {p['task']} | {p['left_arm']} | {p['right_arm']} | {p['matched_items']} | {p['mean_delta']:.4f} | {p['left_wins']} | {p['ties']} | {p['right_wins']} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="append", required=True, type=Path, help="runner JSONL, repeatable")
    parser.add_argument("--scores", action="append", default=[], type=Path, help="canonical score JSONL, repeatable")
    parser.add_argument("--json-output", required=True, type=Path)
    parser.add_argument("--markdown-output", required=True, type=Path)
    args = parser.parse_args(argv)
    raw, raw_sources = read_jsonl(args.raw, "runner")
    scores, score_sources = read_jsonl(args.scores, "canonical_score")
    report = aggregate(raw, scores, [*raw_sources, *score_sources])
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.markdown_output.write_text(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
