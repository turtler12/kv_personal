"""Campaign-level report generator for real KV-transfer evidence artifacts.

The CLI is intentionally read-only with respect to campaign inputs. It accepts
partially populated campaign directories and emits only values present in the
provided JSON artifacts, plus deterministic hashes and reproduction commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "kv-transfer-campaign-summary/v1"


@dataclass(frozen=True)
class InputArtifact:
    role: str
    path: Path
    payload: Any
    sha256: str
    size_bytes: int


def load_json_artifact(role: str, path: Path | None) -> InputArtifact | None:
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    data = path.read_bytes()
    return InputArtifact(role=role, path=path, payload=payload, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def maybe_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def percent(value: Any) -> str:
    number = maybe_number(value)
    return "not reported" if number is None else f"{100.0 * number:.2f}%"


def scalar(value: Any) -> str:
    if value is None:
        return "not reported"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (str, int, bool)):
        return str(value)
    return "`" + json.dumps(value, sort_keys=True) + "`"


def get_path(obj: Any, candidates: Sequence[Sequence[str]]) -> Any:
    for path in candidates:
        cur = obj
        ok = True
        for key in path:
            if isinstance(cur, Mapping) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def find_first_mapping(obj: Any, keys: set[str]) -> Mapping[str, Any] | None:
    if isinstance(obj, Mapping):
        if any(k in obj for k in keys):
            return obj
        for value in obj.values():
            found = find_first_mapping(value, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_first_mapping(value, keys)
            if found is not None:
                return found
    return None


def summarize_audit(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {"available": False}
    selected = payload.get("selected") if isinstance(payload.get("selected"), Mapping) else None
    mapper = selected or find_first_mapping(payload, {"rank", "alpha", "lambda", "ridge_lambda", "layer", "k"}) or {}
    direct = find_first_mapping(payload, {"direct", "direct_score", "direct_loss"}) or {}
    ridge = find_first_mapping(payload, {"ridge", "ridge_score", "ridge_loss", "ridge_lambda"}) or {}
    conclusion = get_path(payload, [("conclusion",), ("verdict",), ("acceptance", "verdict")])
    return {
        "available": True,
        "campaign_id": get_path(payload, [("campaign_id",), ("campaign", "id"), ("run_id",)]),
        "protocol": get_path(payload, [("protocol",), ("protocol_path",), ("config",)]),
        "selected_mapper_parameters": {k: mapper.get(k) for k in sorted(mapper) if isinstance(k, str) and k in {"rank", "alpha", "lambda", "ridge_lambda", "layer", "layers", "k", "seed", "variant", "adapter"}},
        "direct_comparison": direct,
        "ridge_comparison": ridge,
        "reported_conclusion": conclusion,
    }


def aggregate_rows(rows: Iterable[Mapping[str, Any]], group_keys: Sequence[str], metric_keys: Sequence[str]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[tuple[Any, ...], int] = defaultdict(int)
    for row in rows:
        group = tuple(row.get(k) for k in group_keys)
        counts[group] += 1
        for metric in metric_keys:
            n = maybe_number(row.get(metric))
            if n is not None:
                buckets[group][metric].append(n)
    out = []
    for group in sorted(counts, key=lambda x: tuple(str(v) for v in x)):
        record = {k: v for k, v in zip(group_keys, group)} | {"n": counts[group]}
        for metric, values in buckets[group].items():
            record[f"mean_{metric}"] = statistics.fmean(values)
            if len(values) > 1:
                record[f"stdev_{metric}"] = statistics.stdev(values)
                record[f"normal_95ci_{metric}"] = [statistics.fmean(values) - 1.96 * statistics.stdev(values) / math.sqrt(len(values)), statistics.fmean(values) + 1.96 * statistics.stdev(values) / math.sqrt(len(values))]
        out.append(record)
    return out


def summarize_ruler(eval_payload: Any, acceptance_payload: Any) -> dict[str, Any]:
    rows = eval_payload.get("per_example", []) if isinstance(eval_payload, Mapping) else []
    rows = [r for r in rows if isinstance(r, Mapping)]
    acceptance = acceptance_payload if isinstance(acceptance_payload, Mapping) else {}
    return {
        "available": bool(eval_payload or acceptance_payload),
        "verdict": get_path(acceptance, [("verdict",), ("conclusion",), ("accepted",)]),
        "checks": acceptance.get("checks") if isinstance(acceptance.get("checks"), list) else None,
        "by_task": aggregate_rows(rows, ["variant", "task"], ["f1", "exact_match", "score"]),
        "by_length": aggregate_rows(rows, ["variant", "context_length"], ["f1", "exact_match", "score"]),
        "by_position": aggregate_rows(rows, ["variant", "position"], ["f1", "exact_match", "score"]),
        "native_relative": eval_payload.get("native_relative") if isinstance(eval_payload, Mapping) else None,
    }


def summarize_longbench(payload: Any) -> dict[str, Any]:
    rows = payload.get("per_example", payload.get("results", [])) if isinstance(payload, Mapping) else []
    rows = [r for r in rows if isinstance(r, Mapping)]
    disagreements = [r for r in rows if r.get("target_native_answer") is not None and r.get("mapped_answer") is not None and r.get("target_native_answer") != r.get("mapped_answer")]
    return {
        "available": isinstance(payload, Mapping),
        "overall": payload.get("overall") if isinstance(payload, Mapping) else None,
        "by_category": aggregate_rows(rows, ["variant", "category"], ["correct", "score"]),
        "by_length": aggregate_rows(rows, ["variant", "length",], ["correct", "score"]),
        "disagreement_summary": {"n": len(disagreements), "examples": disagreements[:10]},
    }


def summarize_ttft_cost(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {"available": False}
    return {
        "available": True,
        "ttft": get_path(payload, [("ttft",), ("time_to_first_token",), ("latency",)]),
        "cost": get_path(payload, [("cost",), ("costs",), ("economics",)]),
        "break_even": get_path(payload, [("break_even",), ("breakeven",), ("economics", "break_even")]),
        "raw_summary": {k: v for k, v in payload.items() if isinstance(v, (int, float, str, bool, dict, list))},
    }


def conclusion(summary: Mapping[str, Any]) -> str:
    values = [summary.get("ruler", {}).get("verdict"), summary.get("audit", {}).get("reported_conclusion")]
    text = " ".join(str(v).lower() for v in values if v is not None)
    if any(word in text for word in ("reject", "fail", "false")):
        return "reject"
    if any(word in text for word in ("pass", "accept", "true")):
        return "pass"
    return "inconclusive"


def render_table(rows: Sequence[Mapping[str, Any]], max_rows: int = 50) -> str:
    if not rows:
        return "No reported rows."
    keys = list(dict.fromkeys(k for row in rows[:max_rows] for k in row.keys()))
    lines = ["| " + " | ".join(keys) + " |", "|" + "|".join("---" for _ in keys) + "|"]
    for row in rows[:max_rows]:
        lines.append("| " + " | ".join(scalar(row.get(k)) for k in keys) + " |")
    if len(rows) > max_rows:
        lines.append(f"\nShowing {max_rows} of {len(rows)} rows.")
    return "\n".join(lines)


def render_markdown(summary: Mapping[str, Any]) -> str:
    lines = [f"# KV-transfer campaign report", "", f"Conclusion: **{summary['conclusion']}**", "", "## Provenance", "", "| Role | Path | SHA256 | Bytes |", "|---|---|---|---:|"]
    for item in summary["provenance"]:
        lines.append(f"| {item['role']} | `{item['path']}` | `{item['sha256']}` | {item['size_bytes']} |")
    lines += ["", "## Selected mapper parameters", "", render_table([summary["audit"].get("selected_mapper_parameters", {})]), "", "## Direct and ridge comparisons", "", "### Direct", render_table([summary["audit"].get("direct_comparison", {})]), "", "### Ridge", render_table([summary["audit"].get("ridge_comparison", {})]), "", "## RULER", "", f"Acceptance verdict: {scalar(summary['ruler'].get('verdict'))}", "", "### By task", render_table(summary["ruler"].get("by_task") or []), "", "### By length", render_table(summary["ruler"].get("by_length") or []), "", "### By position", render_table(summary["ruler"].get("by_position") or []), "", "## LongBench", "", "### By category", render_table(summary["longbench"].get("by_category") or []), "", "### By length", render_table(summary["longbench"].get("by_length") or []), "", "### Disagreements", "", render_table([summary["longbench"].get("disagreement_summary", {})]), "", "## TTFT, cost, and break-even", "", "### TTFT", render_table([summary["ttft_cost"].get("ttft") or {}]), "", "### Cost", render_table([summary["ttft_cost"].get("cost") or {}]), "", "### Break-even", render_table([summary["ttft_cost"].get("break_even") or {}]), "", "## Confidence intervals", "", "Normal 95% confidence intervals are reported only where at least two numeric synthetic or evaluation observations exist. Missing intervals mean the input artifacts did not report enough numeric observations.", "", "## Limitations", "", "- This report never invents absent values. Sections with missing artifacts or fields are marked as not reported.", "- Confidence intervals are descriptive unless the upstream artifact documents preregistered inference.", "- Pass/reject is derived only from provided acceptance or audit verdict fields.", "", "## Exact reproduction commands", "", "```bash", *summary["reproduction_commands"], "```", ""]
    return "\n".join(lines)


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    artifacts = [a for a in [load_json_artifact("audit", args.audit_json), load_json_artifact("ruler_eval", args.ruler_eval_json), load_json_artifact("ruler_acceptance", args.ruler_acceptance_json), load_json_artifact("longbench", args.longbench_json), load_json_artifact("ttft_cost", args.ttft_cost_json)] if a is not None]
    by_role = {a.role: a.payload for a in artifacts}
    summary = {
        "schema_version": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": [{"role": a.role, "path": str(a.path), "sha256": a.sha256, "size_bytes": a.size_bytes} for a in artifacts],
        "audit": summarize_audit(by_role.get("audit")),
        "ruler": summarize_ruler(by_role.get("ruler_eval"), by_role.get("ruler_acceptance")),
        "longbench": summarize_longbench(by_role.get("longbench")),
        "ttft_cost": summarize_ttft_cost(by_role.get("ttft_cost")),
        "reproduction_commands": ["python -m research.router.research.real_kv_transfer.campaign_report " + " ".join(args.original_argv)],
    }
    summary["conclusion"] = conclusion(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build machine-readable and blog-ready KV-transfer campaign reports from available JSON artifacts.")
    p.add_argument("--audit-json", type=Path)
    p.add_argument("--ruler-eval-json", type=Path)
    p.add_argument("--ruler-acceptance-json", type=Path)
    p.add_argument("--longbench-json", type=Path)
    p.add_argument("--ttft-cost-json", type=Path)
    p.add_argument("--summary-out", type=Path, required=True)
    p.add_argument("--markdown-out", type=Path, required=True)
    p.add_argument("--manifest-out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.original_argv = list(argv) if argv is not None else sys.argv[1:]
    summary = build_summary(args)
    write_json(args.summary_out, summary)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(render_markdown(summary), encoding="utf-8")
    manifest_paths = [args.summary_out, args.markdown_out]
    write_json(args.manifest_out, {"algorithm": "sha256", "entries": [{"path": str(p), "sha256": sha256_file(p), "size_bytes": p.stat().st_size} for p in manifest_paths]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
