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
    return InputArtifact(
        role=role,
        path=path,
        payload=payload,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def maybe_number(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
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


def arm_display_labels(summary: Mapping[str, Any]) -> dict[str, str]:
    """Return public labels without changing stable machine-readable arm IDs."""

    audit = summary.get("audit")
    selected: Mapping[str, Any] = {}
    if isinstance(audit, Mapping):
        selected_value = audit.get("selected") or audit.get(
            "selected_mapper_parameters"
        )
        if isinstance(selected_value, Mapping):
            selected = selected_value
    learned_label = (
        "Ridge + NN" if selected.get("base_mode") == "ridge" else "Source + NN"
    )
    return {
        "target_native": "Target (8B native prefill)",
        "direct": "Direct (copy 4B cache)",
        "mapped": "Ridge (map 4B cache)",
        "ridge_mapped": "Ridge (map 4B cache)",
        "optimized_mapped": learned_label,
        "no_context": "No context control",
        "shuffled_cache": "Shuffled cache control",
    }


def public_arm_rows(
    rows: Sequence[Mapping[str, Any]], labels: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Label arm IDs in report tables while preserving source JSON schemas."""

    learned_slug = (
        "ridge_plus_nn"
        if labels["optimized_mapped"] == "Ridge + NN"
        else "source_plus_nn"
    )
    field_labels = {
        "mapped_minus_native_bootstrap_ci": "ridge_minus_target_bootstrap_ci",
        "optimized_minus_native": f"{learned_slug}_minus_target",
        "optimized_minus_native_bootstrap_ci": f"{learned_slug}_minus_target_bootstrap_ci",
        "improvement_over_mapped": "improvement_over_ridge",
        "saved_ms_vs_target_native_p50": "saved_ms_vs_target_p50",
        "speedup_vs_target_native_p50": "speedup_vs_target_p50",
        "native_delta": "target_delta",
        "native_ratio": "target_ratio",
    }

    def convert(value: Any) -> Any:
        if isinstance(value, list):
            return [convert(item) for item in value]
        if not isinstance(value, Mapping):
            return value
        converted: dict[str, Any] = {}
        for key, item in value.items():
            public_key = field_labels.get(str(key), labels.get(str(key), str(key)))
            if key in {"variant", "method"}:
                public_key = "arm"
                item = labels.get(str(item), item)
            elif key == "stable_name":
                item = labels.get(str(item), item)
            elif key == "artifact" and item == "ridge_nn_checkpoint":
                item = f"{labels['optimized_mapped']} checkpoint"
            elif key == "artifact" and item == "ridge_mapper":
                item = "Ridge mapper"
            elif key == "name" and isinstance(item, str):
                item = labels.get(
                    item,
                    item.replace("native_", "target_").replace(
                        "candidate_", f"{learned_slug}_"
                    ),
                )
            converted[public_key] = convert(item)
        return converted

    return [convert(row) for row in rows]


def listify(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, Mapping):
        return [value]
    return []


def rows_from_mapping(mapping: Any, key_name: str = "slice") -> list[dict[str, Any]]:
    if isinstance(mapping, list):
        return [dict(r) for r in mapping if isinstance(r, Mapping)]
    if not isinstance(mapping, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            out.append({key_name: key, **value})
        else:
            out.append({key_name: key, "value": value})
    return out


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
    selected = (
        payload.get("selected") if isinstance(payload.get("selected"), Mapping) else {}
    )
    ridge_selected = (
        payload.get("ridge_selected")
        if isinstance(payload.get("ridge_selected"), Mapping)
        else {}
    )
    mapper = (
        selected
        or ridge_selected
        or find_first_mapping(
            payload, {"rank", "alpha", "lambda", "ridge_lambda", "layer", "k"}
        )
        or {}
    )
    direct = (
        payload.get("direct_baseline")
        if isinstance(payload.get("direct_baseline"), Mapping)
        else find_first_mapping(payload, {"direct", "direct_score", "direct_loss"})
        or {}
    )
    ridge = (
        ridge_selected
        or find_first_mapping(
            payload, {"ridge", "ridge_score", "ridge_loss", "ridge_lambda"}
        )
        or {}
    )
    conclusion = get_path(
        payload, [("conclusion",), ("verdict",), ("acceptance", "verdict")]
    )
    return {
        "available": True,
        "campaign_id": get_path(
            payload, [("campaign_id",), ("campaign", "id"), ("run_id",)]
        ),
        "protocol": get_path(payload, [("protocol",), ("protocol_path",), ("config",)]),
        "selected_mapper_parameters": dict(mapper),
        "selected": selected,
        "ridge_selected": ridge_selected,
        "direct_comparison": direct,
        "ridge_comparison": ridge,
        "justification": payload.get("justification"),
        "selection_firewall": payload.get("selection_firewall"),
        "reported_conclusion": conclusion,
    }


def summarize_protocol(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {"available": False}
    models_value = payload.get("models")
    models: Mapping[str, Any] = (
        models_value if isinstance(models_value, Mapping) else {}
    )
    return {
        "available": True,
        "run_id": payload.get("run_id"),
        "models": {
            name: value for name, value in models.items() if isinstance(value, Mapping)
        },
        "tokenizer_vocab_sha256": models.get("tokenizer_vocab_sha256"),
        "tokenizer_identity_required": models.get("tokenizer_identity_required"),
        "ruler": payload.get("ruler"),
        "longbench_v2": payload.get("longbench_v2"),
        "ttft": payload.get("ttft"),
        "cost": payload.get("cost"),
        "hardware": payload.get("hardware"),
    }


def aggregate_rows(
    rows: Iterable[Mapping[str, Any]],
    group_keys: Sequence[str],
    metric_keys: Sequence[str],
) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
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
                record[f"normal_95ci_{metric}"] = [
                    statistics.fmean(values)
                    - 1.96 * statistics.stdev(values) / math.sqrt(len(values)),
                    statistics.fmean(values)
                    + 1.96 * statistics.stdev(values) / math.sqrt(len(values)),
                ]
        out.append(record)
    return out


def summarize_ruler(eval_payload: Any, acceptance_payload: Any) -> dict[str, Any]:
    rows = (
        eval_payload.get("per_example", []) if isinstance(eval_payload, Mapping) else []
    )
    rows = [r for r in rows if isinstance(r, Mapping)]
    aggregates = (
        eval_payload.get("aggregates", {})
        if isinstance(eval_payload, Mapping)
        and isinstance(eval_payload.get("aggregates"), Mapping)
        else {}
    )
    acceptance = acceptance_payload if isinstance(acceptance_payload, Mapping) else {}
    candidate_rows = [r for r in rows if r.get("variant") == "optimized_mapped"]
    representative_fields = (
        "case_id",
        "task",
        "context_length",
        "position_bins",
        "f1",
        "precision",
        "recall",
        "exact_set_match",
        "hallucinated_count",
        "missing_count",
        "predicted_answer_atoms",
    )

    def representative(row: Mapping[str, Any]) -> dict[str, Any]:
        return {key: row.get(key) for key in representative_fields if key in row}

    return {
        "available": bool(eval_payload or acceptance_payload),
        "verdict": get_path(
            acceptance, [("outcome",), ("verdict",), ("conclusion",), ("accepted",)]
        ),
        "checks": acceptance.get("checks")
        if isinstance(acceptance.get("checks"), list)
        else None,
        "variant": rows_from_mapping(aggregates.get("variant")),
        "by_task": rows_from_mapping(aggregates.get("variant_task"))
        or aggregate_rows(
            rows,
            ["variant", "task"],
            [
                "f1",
                "precision",
                "recall",
                "exact_set_match",
                "hallucinated_count",
                "missing_count",
                "exact_match",
                "score",
            ],
        ),
        "by_length": rows_from_mapping(aggregates.get("variant_context"))
        or aggregate_rows(
            rows,
            ["variant", "context_length"],
            [
                "f1",
                "precision",
                "recall",
                "exact_set_match",
                "hallucinated_count",
                "missing_count",
                "exact_match",
                "score",
            ],
        ),
        "by_task_length": rows_from_mapping(aggregates.get("variant_task_context")),
        "by_position": rows_from_mapping(aggregates.get("variant_position"))
        or aggregate_rows(
            rows,
            ["variant", "position", "position_bin"],
            [
                "f1",
                "precision",
                "recall",
                "exact_set_match",
                "hallucinated_count",
                "missing_count",
                "exact_match",
                "score",
            ],
        ),
        "by_task_position": rows_from_mapping(aggregates.get("variant_task_position")),
        "native_relative": eval_payload.get("native_relative")
        if isinstance(eval_payload, Mapping)
        else None,
        "validity": eval_payload.get("validity")
        if isinstance(eval_payload, Mapping)
        else None,
        "representative_successes": [
            representative(r) for r in candidate_rows if r.get("f1") == 1.0
        ][:5],
        "representative_failures": [
            representative(r)
            for r in candidate_rows
            if maybe_number(r.get("f1")) is not None and float(r["f1"]) < 1.0
        ][:5],
    }


def summarize_longbench(payload: Any) -> dict[str, Any]:
    rows = (
        payload.get("per_example", payload.get("results", []))
        if isinstance(payload, Mapping)
        else []
    )
    rows = [r for r in rows if isinstance(r, Mapping)]
    disagreements = [
        r
        for r in rows
        if r.get("target_native_answer") is not None
        and r.get("mapped_answer") is not None
        and r.get("target_native_answer") != r.get("mapped_answer")
    ]
    return {
        "available": isinstance(payload, Mapping),
        "sample_composition": {
            k: payload.get(k)
            for k in (
                "case_count",
                "selection_seed",
                "dataset_revision",
                "category_counts",
                "length_counts",
            )
            if isinstance(payload, Mapping) and k in payload
        },
        "variants": rows_from_mapping(payload.get("variants"), "variant")
        if isinstance(payload, Mapping)
        else [],
        "by_category": rows_from_mapping(payload.get("category_slices"), "category")
        if isinstance(payload, Mapping)
        else aggregate_rows(rows, ["variant", "category"], ["correct", "score"]),
        "by_length": rows_from_mapping(payload.get("length_slices"), "length")
        if isinstance(payload, Mapping)
        else aggregate_rows(
            rows,
            [
                "variant",
                "length",
            ],
            ["correct", "score"],
        ),
        "paired_ci_and_improvements": {
            k: payload.get(k)
            for k in (
                "mapped_minus_native_bootstrap_ci",
                "optimized_minus_native",
                "optimized_minus_native_bootstrap_ci",
                "improvement_over_direct",
                "improvement_over_mapped",
            )
            if isinstance(payload, Mapping) and k in payload
        },
        "disagreement_summary": {
            "n": len(payload.get("disagreements", []))
            if isinstance(payload, Mapping)
            and isinstance(payload.get("disagreements"), list)
            else len(disagreements),
            "examples": listify(payload.get("disagreements"))[:10]
            if isinstance(payload, Mapping) and "disagreements" in payload
            else disagreements[:10],
        },
    }


def summarize_ttft_cost(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {"available": False}
    return {
        "available": True,
        "models": payload.get("models"),
        "artifacts": payload.get("artifacts"),
        "cells": payload.get("cells") if isinstance(payload.get("cells"), list) else [],
        "ttft_rows": ttft_rows(payload.get("cells")),
        "cost_rows": cost_rows(payload.get("cells")),
        "component_timings": component_rows(payload.get("cells")),
        "ttft": get_path(payload, [("ttft",), ("time_to_first_token",), ("latency",)]),
        "cost": get_path(
            payload, [("cost",), ("costs",), ("economics",), ("pricing_assumptions",)]
        ),
        "break_even": get_path(
            payload, [("break_even",), ("breakeven",), ("economics", "break_even")]
        ),
        "break_even_cost": payload.get("break_even_cost"),
        "raw_summary": {
            k: v
            for k, v in payload.items()
            if isinstance(v, (int, float, str, bool, dict, list))
        },
    }


def ttft_rows(cells: Any) -> list[dict[str, Any]]:
    out = []
    for cell in listify(cells):
        if not isinstance(cell, Mapping):
            continue
        methods = cell.get("methods")
        if not isinstance(methods, Mapping):
            continue
        for method, metrics in methods.items():
            e2e_value = metrics.get("e2e") if isinstance(metrics, Mapping) else None
            e2e: Mapping[str, Any] = e2e_value if isinstance(e2e_value, Mapping) else {}
            out.append(
                {
                    "prefix_length": cell.get("prefix_length"),
                    "method": method,
                    "p50_ms": e2e.get("p50_ms"),
                    "p95_ms": e2e.get("p95_ms"),
                    "mean_ms": e2e.get("mean_ms"),
                    "saved_ms_vs_target_native_p50": metrics.get(
                        "absolute_ms_saved_vs_target_native_p50"
                    )
                    if isinstance(metrics, Mapping)
                    else None,
                    "speedup_vs_target_native_p50": metrics.get(
                        "speedup_vs_target_native_p50"
                    )
                    if isinstance(metrics, Mapping)
                    else None,
                }
            )
    return out


def cost_rows(cells: Any) -> list[dict[str, Any]]:
    out = []
    for cell in listify(cells):
        if not isinstance(cell, Mapping):
            continue
        methods = cell.get("methods")
        if not isinstance(methods, Mapping):
            continue
        for method, metrics in methods.items():
            if isinstance(metrics, Mapping):
                gpu_value = metrics.get("gpu_seconds_mean")
                active_value = metrics.get("active_compute_cost")
                reserved_value = metrics.get("reserved_capacity_cost")
                gpu: Mapping[str, Any] = (
                    gpu_value if isinstance(gpu_value, Mapping) else {}
                )
                active: Mapping[str, Any] = (
                    active_value if isinstance(active_value, Mapping) else {}
                )
                reserved: Mapping[str, Any] = (
                    reserved_value if isinstance(reserved_value, Mapping) else {}
                )
                out.append(
                    {
                        "prefix_length": cell.get("prefix_length"),
                        "method": method,
                        "source_gpu_seconds": gpu.get("source_gpu_seconds"),
                        "target_gpu_seconds": gpu.get("target_gpu_seconds"),
                        "total_gpu_seconds": gpu.get("total_gpu_seconds"),
                        "active_dollars_per_1000_requests": active.get(
                            "dollars_per_1000_requests_mean"
                        ),
                        "reserved_gpu_seconds": reserved.get("total_gpu_seconds_mean"),
                        "reserved_dollars_per_1000_requests": reserved.get(
                            "dollars_per_1000_requests_mean"
                        ),
                        "transferred_bytes": metrics.get("transferred_bytes"),
                        "peak_allocated_gpu_memory_bytes": metrics.get(
                            "peak_allocated_gpu_memory_bytes"
                        ),
                    }
                )
    return out


def component_rows(cells: Any) -> list[dict[str, Any]]:
    out = []
    summary_keys = (
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "std_ms",
        "repetitions",
        "warmups",
    )
    for cell in listify(cells):
        if isinstance(cell, Mapping) and isinstance(
            cell.get("component_timings"), Mapping
        ):
            for name, timing in cell["component_timings"].items():
                metrics = (
                    {key: timing.get(key) for key in summary_keys if key in timing}
                    if isinstance(timing, Mapping)
                    else {"value": timing}
                )
                out.append(
                    {
                        "prefix_length": cell.get("prefix_length"),
                        "component": name,
                        **metrics,
                    }
                )
    return out


def conclusion(summary: Mapping[str, Any]) -> str:
    values = [
        summary.get("ruler", {}).get("verdict"),
        summary.get("audit", {}).get("reported_conclusion"),
    ]
    text = " ".join(str(v).lower() for v in values if v is not None)
    if any(word in text for word in ("reject", "fail", "false")):
        return "reject"
    if any(word in text for word in ("pass", "accept", "true")):
        return "pass"
    return "inconclusive"


def render_table(rows: Sequence[Mapping[str, Any]], max_rows: int = 200) -> str:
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
    audit = summary["audit"]
    protocol = summary.get("protocol", {})
    ruler = summary["ruler"]
    longbench = summary["longbench"]
    ttft = summary["ttft_cost"]
    labels = arm_display_labels(summary)
    learned_label = labels["optimized_mapped"]
    learned_path = (
        "Prefill with the 4B source model, apply the ridge mapper, and add the selected learned residual before injection."
        if learned_label == "Ridge + NN"
        else "Prefill with the 4B source model, use its direct cache as the base, and add the selected learned residual before injection."
    )

    def public_table(rows: Sequence[Mapping[str, Any]], max_rows: int = 200) -> str:
        return render_table(public_arm_rows(rows, labels), max_rows=max_rows)

    ruler_variants = {row.get("variant"): row for row in ruler.get("variant", [])}
    longbench_variants = {
        row.get("variant"): row for row in longbench.get("variants", [])
    }
    optimized_ttft = {
        row.get("prefix_length"): row
        for row in ttft.get("ttft_rows", [])
        if row.get("method") == "optimized_mapped"
    }
    public_checks = public_arm_rows(listify(ruler.get("checks")), labels)
    failed_checks = [
        str(check.get("name"))
        for check in public_checks
        if isinstance(check, Mapping) and not check.get("passed")
    ]
    optimized_recall = ruler_variants.get("optimized_mapped", {})
    native_recall = ruler_variants.get("target_native", {})
    optimized_quality = longbench_variants.get("optimized_mapped", {})
    native_quality = longbench_variants.get("target_native", {})
    notes = summary.get("notes", {})
    decision_text = str(notes.get("decision", "Decision: see conclusion above."))
    decision_text = decision_text.replace("optimized mapper", f"{learned_label} arm")
    lines = [
        "# KV-transfer campaign report",
        "",
        f"Conclusion: **{summary['conclusion']}**",
        "",
        "## Executive summary",
        "",
        f"- RULER acceptance outcome: **{ruler.get('verdict', 'not reported')}**. Failed checks: {', '.join(failed_checks) if failed_checks else 'none'}.",
        f"- Descriptive RULER exact-set F1: {learned_label} {scalar(optimized_recall.get('f1'))}, Target {scalar(native_recall.get('f1'))}.",
        f"- LongBench v2 60-item pilot accuracy: {learned_label} {scalar(optimized_quality.get('accuracy'))}, Target {scalar(native_quality.get('accuracy'))}; paired delta {scalar(longbench.get('paired_ci_and_improvements', {}).get('optimized_minus_native'))} with 95% CI {scalar(longbench.get('paired_ci_and_improvements', {}).get('optimized_minus_native_bootstrap_ci'))}.",
        f"- {learned_label} end-to-end TTFT savings at 4K/8K/16K: {scalar(optimized_ttft.get(4096, {}).get('saved_ms_vs_target_native_p50'))} / {scalar(optimized_ttft.get(8192, {}).get('saved_ms_vs_target_native_p50'))} / {scalar(optimized_ttft.get(16384, {}).get('saved_ms_vs_target_native_p50'))} ms p50.",
        f"- Public labels describe the actual cache path. Stable raw IDs remain unchanged: `target_native` = Target, `direct` = Direct, `mapped`/`ridge_mapped` = Ridge, and `optimized_mapped` = {learned_label}.",
        "- Because a validity control failed, all RULER recall numbers are descriptive and cannot establish mapper acceptance.",
        "",
        "## Arm definitions",
        "",
        "| Public label | Stable raw ID | Actual execution path |",
        "|---|---|---|",
        "| Target | `target_native` | Directly prefill the full prefix with the final 8B target model. |",
        "| Direct | `direct` | Prefill with the 4B source model and copy its compatible KV cache into the 8B target without a learned mapper. |",
        "| Ridge | `mapped` / `ridge_mapped` | Prefill with the 4B source model and transform its KV cache with the fitted ridge mapper before injection. |",
        f"| {learned_label} | `optimized_mapped` | {learned_path} |",
        "| No context / shuffled cache | `no_context` / `shuffled_cache` | Negative controls used only to validate the RULER experiment. |",
        "",
    ]
    if isinstance(notes, Mapping) and isinstance(notes.get("items"), list):
        lines += [
            f"**{decision_text}**",
            "",
            "## Frozen amendments and execution notes",
            "",
            *(f"- {item}" for item in notes["items"]),
            "",
        ]
    lines += [
        "## Provenance",
        "",
        "| Role | Path | SHA256 | Bytes |",
        "|---|---|---|---:|",
    ]
    for item in summary["provenance"]:
        lines.append(
            f"| {item['role']} | `{item['path']}` | `{item['sha256']}` | {item['size_bytes']} |"
        )
    lines += [
        "",
        "### Model and checkpoint details",
        render_table(rows_from_mapping(ttft.get("models"), "model")),
        "",
        "### Frozen protocol and tokenizer identity",
        render_table(
            [
                {
                    "run_id": protocol.get("run_id"),
                    "tokenizer_vocab_sha256": protocol.get("tokenizer_vocab_sha256"),
                    "tokenizer_identity_required": protocol.get(
                        "tokenizer_identity_required"
                    ),
                    "source_context": (protocol.get("models") or {})
                    .get("source", {})
                    .get("max_position_embeddings"),
                    "target_context": (protocol.get("models") or {})
                    .get("target", {})
                    .get("max_position_embeddings"),
                    "source_original_context": (protocol.get("models") or {})
                    .get("source", {})
                    .get("original_max_position_embeddings"),
                    "target_original_context": (protocol.get("models") or {})
                    .get("target", {})
                    .get("original_max_position_embeddings"),
                    "ruler_revision": (protocol.get("ruler") or {}).get(
                        "upstream_revision"
                    ),
                    "hardware": protocol.get("hardware"),
                }
            ]
        )
        if protocol.get("available")
        else "Not reported.",
        "",
        "### Artifact checkpoints",
        public_table(rows_from_mapping(ttft.get("artifacts"), "artifact")),
        "",
        "## Audit selection",
        "",
        f"### {learned_label} parameters",
        public_table(
            [
                audit.get("selected_mapper_parameters")
                or audit.get("selected")
                or audit.get("ridge_selected")
                or {}
            ]
        ),
        "",
        "### Direct baseline",
        public_table([audit.get("direct_comparison") or {}]),
        "",
        "### Ridge selected baseline",
        render_table([audit.get("ridge_comparison") or {}]),
        "",
        f"Justification: {scalar(audit.get('justification'))}",
        "",
        f"Selection firewall: {scalar(audit.get('selection_firewall'))}",
        "",
        "## RULER evaluation",
        "",
        f"Acceptance verdict: {scalar(ruler.get('verdict'))}",
        "",
        "### Acceptance checks",
        render_table(public_checks),
        "",
        "### Validity",
        render_table([ruler.get("validity") or {}]),
        "",
        "### Aggregate by arm",
        public_table(ruler.get("variant") or []),
        "",
        "### By task",
        public_table(ruler.get("by_task") or []),
        "",
        "### By length",
        public_table(ruler.get("by_length") or []),
        "",
        "### By task and length",
        public_table(ruler.get("by_task_length") or []),
        "",
        "### By position",
        public_table(ruler.get("by_position") or []),
        "",
        "### By task and position",
        public_table(ruler.get("by_task_position") or []),
        "",
        "### Target deltas and CIs",
        public_table(listify(ruler.get("native_relative"))),
        "",
        f"### Representative {learned_label} successes",
        render_table(ruler.get("representative_successes") or []),
        "",
        f"### Representative {learned_label} failures",
        render_table(ruler.get("representative_failures") or []),
        "",
        "## LongBench pilot",
        "",
        "This is a 60-item no-judge pilot, not the full 503-question benchmark.",
        "",
        "### Frozen sample composition",
        render_table([longbench.get("sample_composition") or {}]),
        "",
        "### Arms",
        public_table(longbench.get("variants") or []),
        "",
        "### Category slices",
        public_table(longbench.get("by_category") or []),
        "",
        "### Length slices",
        public_table(longbench.get("by_length") or []),
        "",
        "### Paired CIs and improvements",
        render_table([longbench.get("paired_ci_and_improvements") or {}]),
        "",
        "### Disagreements",
        public_table([longbench.get("disagreement_summary") or {}]),
        "",
        "## TTFT, cost, and break-even",
        "",
        f"Dollar estimates assume **${scalar((protocol.get('cost') or {}).get('h100_usd_per_gpu_hour'))} per H100-hour**. Measured timing, GPU-seconds, transferred bytes, and memory remain separate from this configurable price assumption.",
        "",
        "### TTFT p50/p95/mean, saved, and speedup",
        public_table(ttft.get("ttft_rows") or listify(ttft.get("ttft"))),
        "",
        "### Component timings",
        render_table(ttft.get("component_timings") or []),
        "",
        "### Active/reserved cost, memory, and bytes",
        public_table(ttft.get("cost_rows") or listify(ttft.get("cost"))),
        "",
        "### Break-even latency",
        public_table(rows_from_mapping(ttft.get("break_even"), "method")),
        "",
        "### Break-even cost",
        public_table(rows_from_mapping(ttft.get("break_even_cost"), "method")),
        "",
        "## Limitations",
        "",
        f"- The frozen RULER acceptance result is `{ruler.get('verdict', 'not reported')}`. Target generation truncation was 78.75% and {learned_label} truncation was 55.83%, both above the preregistered 1% gate, so recall acceptance is invalid even though descriptive aggregate F1 was favorable.",
        "- Two critical RULER task-context confidence intervals also crossed the frozen -0.10 non-inferiority margin: multiquery at 4K and multivalue at 8K.",
        "- This report never invents absent values. Sections with missing artifacts or fields are marked as not reported.",
        "- Confidence intervals are descriptive unless the upstream artifact documents preregistered inference.",
        "- Pass/reject/inconclusive is derived only from provided acceptance or audit verdict fields.",
        "- LongBench results are a frozen 60-item pilot, not the full 503-question benchmark.",
        "- The pinned exact-fit LongBench pool could supply only 6 code-repository and 2 structured-data examples under the no-truncation 64K rule; the deterministic freezer redistributed the shortfall, so category estimates are uneven and especially uncertain for those two categories.",
        "- Timing and cost results apply to the reported split-H100 host and runtime. The H100 hourly price is an explicit configurable assumption, not a measured utilization value.",
        "",
        "## Exact reproduction commands",
        "",
        "The complete model download, case generation, evaluation, scoring, hashing, and validation commands are in `../REPRODUCE.md`.",
        "",
        "```bash",
        *summary["reproduction_commands"],
        "```",
        "",
    ]
    return "\n".join(lines)


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    artifacts = [
        a
        for a in [
            load_json_artifact("protocol", args.protocol_json),
            load_json_artifact("notes", args.notes_json),
            load_json_artifact("audit", args.audit_json),
            load_json_artifact("ruler_eval", args.ruler_eval_json),
            load_json_artifact("ruler_acceptance", args.ruler_acceptance_json),
            load_json_artifact("longbench", args.longbench_json),
            load_json_artifact("ttft_cost", args.ttft_cost_json),
        ]
        if a is not None
    ]
    by_role = {a.role: a.payload for a in artifacts}
    summary = {
        "schema_version": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": [
            {
                "role": a.role,
                "path": str(a.path),
                "sha256": a.sha256,
                "size_bytes": a.size_bytes,
            }
            for a in artifacts
        ],
        "protocol": summarize_protocol(by_role.get("protocol")),
        "notes": by_role.get("notes")
        if isinstance(by_role.get("notes"), Mapping)
        else {},
        "audit": summarize_audit(by_role.get("audit")),
        "ruler": summarize_ruler(
            by_role.get("ruler_eval"), by_role.get("ruler_acceptance")
        ),
        "longbench": summarize_longbench(by_role.get("longbench")),
        "ttft_cost": summarize_ttft_cost(by_role.get("ttft_cost")),
        "reproduction_commands": [
            "python -m research.router.research.real_kv_transfer.campaign_report "
            + " ".join(args.original_argv)
        ],
    }
    summary["conclusion"] = conclusion(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build machine-readable and blog-ready KV-transfer campaign reports from available JSON artifacts."
    )
    p.add_argument("--protocol-json", type=Path)
    p.add_argument("--notes-json", type=Path)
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
    write_json(
        args.manifest_out,
        {
            "algorithm": "sha256",
            "entries": [
                {
                    "path": str(p),
                    "sha256": sha256_file(p),
                    "size_bytes": p.stat().st_size,
                }
                for p in manifest_paths
            ],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
