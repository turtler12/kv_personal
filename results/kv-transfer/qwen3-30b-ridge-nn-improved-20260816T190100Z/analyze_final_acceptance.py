#!/usr/bin/env python3
"""Produce the Qwen3-30B tuned-NN final acceptance verdict.

This is the public analysis interface for the live campaign snapshot. It never
uses validation KL as final evidence. A completed verdict requires two disjoint
improved-candidate finals plus the comparable legacy final and their paired
per-sample rows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "live-performance-data.json"
DEFAULT_JSON = HERE / "final-acceptance.json"
DEFAULT_MARKDOWN = HERE / "final-acceptance.md"
SCHEMA_VERSION = "qwen3-30b-tuned-nn-final-acceptance/v1"
AGGREGATE_ABS_TOL = 1e-9
BASELINE_ABS_TOL = 5e-6
EXPECTED_N = 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="return exit code 2 unless the complete final verdict is available",
    )
    return parser.parse_args()


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot summarize an empty array")
    return sum(values) / len(values)


def standard_error(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = mean(values)
    return math.sqrt(
        sum((value - center) ** 2 for value in values) / (len(values) - 1) / len(values)
    )


def t_critical_975(df: int) -> float:
    """Small-df Cornish-Fisher approximation used by the project analyzer."""

    z = NormalDist().inv_cdf(0.975)
    inverse = 1.0 / df
    return (
        z
        + (z**3 + z) * inverse / 4
        + (5 * z**5 + 16 * z**3 + 3 * z) * inverse**2 / 96
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) * inverse**3 / 384
    )


def summarize(values: list[float]) -> dict[str, float | int]:
    center = mean(values)
    error = standard_error(values)
    critical = t_critical_975(len(values) - 1) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": center,
        "standard_error": error,
        "ci95_low": center - critical * error,
        "ci95_high": center + critical * error,
    }


def paired(left: list[float], right: list[float]) -> dict[str, float | int]:
    if len(left) != len(right):
        raise ValueError("paired arrays differ in length")
    return summarize([a - b for a, b in zip(left, right, strict=True)])


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content)
    os.replace(temporary, path)


def find_record(records: list[dict[str, Any]], path_fragment: str) -> dict[str, Any] | None:
    matches = [record for record in records if path_fragment in str(record.get("path", ""))]
    if len(matches) > 1:
        raise ValueError(f"multiple final records match {path_fragment!r}")
    return matches[0] if matches else None


def row_metric(rows: list[dict[str, Any]], key: str) -> list[float]:
    try:
        return [float(row[key]) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"final samples lack numeric {key}") from exc


def validate_aggregate(summary: dict[str, Any], rows: list[dict[str, Any]], key: str) -> None:
    if summary.get(key) is None:
        raise ValueError(f"final summary lacks {key}")
    observed = mean(row_metric(rows, key))
    expected = float(summary[key])
    if not math.isclose(observed, expected, rel_tol=0.0, abs_tol=AGGREGATE_ABS_TOL):
        raise ValueError(
            f"{key} aggregate mismatch: summary={expected:.12g}, samples={observed:.12g}"
        )


def analyze_record(
    label: str, record: dict[str, Any], *, expected_offset: int
) -> dict[str, Any]:
    summary = record.get("summary")
    rows = record.get("samples")
    manifest = record.get("sample_manifest")
    if not isinstance(summary, dict):
        raise ValueError(f"{label}: final summary is missing")
    if not isinstance(rows, list):
        raise ValueError(f"{label}: paired final_samples.json is missing")
    if len(rows) != EXPECTED_N:
        raise ValueError(f"{label}: expected {EXPECTED_N} samples, found {len(rows)}")
    if not isinstance(manifest, dict):
        raise ValueError(f"{label}: sample_manifest.json is missing")
    if manifest.get("final_chunk_offset") != expected_offset:
        raise ValueError(
            f"{label}: final chunk offset {manifest.get('final_chunk_offset')!r} "
            f"does not match {expected_offset}"
        )
    manifest_rows = manifest.get("final")
    if not isinstance(manifest_rows, list) or len(manifest_rows) != EXPECTED_N:
        raise ValueError(f"{label}: sample manifest does not contain {EXPECTED_N} finals")

    sample_ids = [str(row.get("sample_id", "")) for row in rows]
    if any(not sample_id for sample_id in sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"{label}: sample IDs are missing or duplicated")
    manifest_ids = [str(row.get("sample_id", "")) for row in manifest_rows]
    if manifest_ids != sample_ids:
        raise ValueError(f"{label}: final sample IDs do not match the sample manifest")
    sample_hashes = {
        str(row.get("sample_id", "")): str(row.get("sha256", ""))
        for row in manifest_rows
    }
    if any(not digest for digest in sample_hashes.values()):
        raise ValueError(f"{label}: sample manifest lacks content hashes")

    for key in ("direct_kl32", "ridge_kl32", "residual_kl32"):
        validate_aggregate(summary, rows, key)

    residual = row_metric(rows, "residual_kl32")
    ridge = row_metric(rows, "ridge_kl32")
    delta = paired(residual, ridge)
    ridge_mean = mean(ridge)
    residual_mean = mean(residual)
    if float(delta["ci95_high"]) < 0:
        verdict = "significantly_better"
    elif float(delta["ci95_low"]) > 0:
        verdict = "significantly_worse"
    elif residual_mean < ridge_mean:
        verdict = "directionally_better_not_significant"
    else:
        verdict = "not_better"

    return {
        "label": label,
        "path": record["path"],
        "sample_ids": sample_ids,
        "sample_hashes": sample_hashes,
        "n": len(rows),
        "direct_kl32": float(summary["direct_kl32"]),
        "ridge_kl32": float(summary["ridge_kl32"]),
        "residual_kl32": float(summary["residual_kl32"]),
        "ridge_top1": (
            None if summary.get("ridge_top1") is None else float(summary["ridge_top1"])
        ),
        "residual_top1": (
            None if summary.get("residual_top1") is None else float(summary["residual_top1"])
        ),
        "relative_kl32_reduction_vs_ridge": (ridge_mean - residual_mean) / ridge_mean,
        "residual_minus_ridge": delta,
        "wins": sum(a < b for a, b in zip(residual, ridge, strict=True)),
        "losses": sum(a > b for a, b in zip(residual, ridge, strict=True)),
        "ties": sum(a == b for a, b in zip(residual, ridge, strict=True)),
        "verdict_vs_ridge": verdict,
        "rows": rows,
    }


def compare_candidates(
    left: dict[str, Any], right: dict[str, Any], label: str
) -> dict[str, Any]:
    left_rows = {str(row["sample_id"]): row for row in left["rows"]}
    right_rows = {str(row["sample_id"]): row for row in right["rows"]}
    if set(left_rows) != set(right_rows):
        raise ValueError(f"{label}: sample IDs differ")
    if left["sample_hashes"] != right["sample_hashes"]:
        raise ValueError(f"{label}: sample content hashes differ")
    ordered_ids = left["sample_ids"]
    for sample_id in ordered_ids:
        for key in ("direct_kl32", "ridge_kl32"):
            left_baseline = float(left_rows[sample_id][key])
            right_baseline = float(right_rows[sample_id][key])
            if not math.isclose(
                left_baseline,
                right_baseline,
                rel_tol=0.0,
                abs_tol=BASELINE_ABS_TOL,
            ):
                raise ValueError(
                    f"{label}: {key} differs for {sample_id} by "
                    f"{abs(left_baseline - right_baseline):.3g}"
                )
    left_values = [float(left_rows[sample_id]["residual_kl32"]) for sample_id in ordered_ids]
    right_values = [float(right_rows[sample_id]["residual_kl32"]) for sample_id in ordered_ids]
    delta = paired(left_values, right_values)
    return {
        "label": label,
        "n": len(ordered_ids),
        "left_minus_right": delta,
        "left_mean": mean(left_values),
        "right_mean": mean(right_values),
        "left_significantly_better": float(delta["ci95_high"]) < 0,
    }


def public_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key not in ("rows", "sample_ids", "sample_hashes")
    }


def validate_provenance(
    selection: dict[str, Any],
    selected_model: dict[str, Any],
    protocol_hotfix: dict[str, Any],
    comparable: dict[str, Any],
    replication: dict[str, Any],
    legacy: dict[str, Any],
) -> None:
    if protocol_hotfix.get("schema_version") != "kv-transfer-live-protocol-hotfix/v1":
        raise ValueError("live protocol hotfix has an unsupported schema")
    for key in (
        "py_compile_passed",
        "packaged_checkpoint_smoke_passed",
        "active_grid_process_unmodified",
    ):
        if protocol_hotfix.get(key) is not True:
            raise ValueError(f"live protocol hotfix did not verify {key}")
    before = protocol_hotfix.get("pre_hotfix_sha256")
    deployed = protocol_hotfix.get("deployed_sha256")
    if not isinstance(before, str) or not isinstance(deployed, str) or before == deployed:
        raise ValueError("live protocol hotfix lacks distinct runner digests")

    selected = selection.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("selection.json lacks the selected candidate")
    for key in ("checkpoint", "rank", "step", "residual_scale", "mapper_digest"):
        if selected.get(key) is None:
            raise ValueError(f"selected candidate lacks {key}")
    if selected_model.get("source") != selected["checkpoint"]:
        raise ValueError("packaged checkpoint source does not match the selected candidate")
    if int(selected_model.get("step", -1)) != int(selected["step"]):
        raise ValueError("packaged checkpoint step does not match the selected candidate")
    if not math.isclose(
        float(selected_model.get("residual_scale", -1)),
        float(selected["residual_scale"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("packaged checkpoint scale does not match the selected candidate")

    expected = {
        "base_mode": "ridge",
        "residual_kind": "linear",
        "rank": int(selected["rank"]),
        "residual_scale": float(selected["residual_scale"]),
        "mapper_digest": selected["mapper_digest"],
    }
    for label, record in (("improved comparable", comparable), ("improved replication", replication)):
        summary = record["summary"]
        for key, value in expected.items():
            observed = summary.get(key)
            matches = (
                math.isclose(float(observed), value, rel_tol=0.0, abs_tol=1e-12)
                if isinstance(value, float) and observed is not None
                else observed == value
            )
            if not matches:
                raise ValueError(
                    f"{label}: {key} {observed!r} does not match selected {value!r}"
                )

    legacy_expected = {
        "base_mode": "ridge",
        "residual_kind": "linear",
        "rank": 8,
        "residual_scale": 0.25,
        "mapper_digest": selected["mapper_digest"],
    }
    for key, value in legacy_expected.items():
        observed = legacy["summary"].get(key)
        matches = (
            math.isclose(float(observed), value, rel_tol=0.0, abs_tol=1e-12)
            if isinstance(value, float) and observed is not None
            else observed == value
        )
        if not matches:
            raise ValueError(
                f"legacy comparable: {key} {observed!r} does not match expected {value!r}"
            )


def analyze(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("training_host"), dict):
        return {
            "schema_version": SCHEMA_VERSION,
            "source_snapshot": str(DEFAULT_INPUT),
            "observed_at_utc": None,
            "validation_used_for_final_verdict": False,
            "selection_provenance": None,
            "missing_requirements": [],
            "status": "invalid",
            "verdict": "final_artifact_validation_failed",
            "error": "snapshot lacks training_host",
            "recommended_llama_strategy": "ridge_only_until_artifacts_are_repaired",
        }
    training = payload["training_host"]
    campaign = training.get("campaign")
    queued = training.get("queued_final")
    if not isinstance(campaign, dict) or not isinstance(queued, dict):
        return {
            "schema_version": SCHEMA_VERSION,
            "source_snapshot": str(DEFAULT_INPUT),
            "observed_at_utc": payload.get("updated_at_utc"),
            "validation_used_for_final_verdict": False,
            "selection_provenance": None,
            "missing_requirements": [],
            "status": "invalid",
            "verdict": "final_artifact_validation_failed",
            "error": "snapshot lacks campaign or queued_final",
            "recommended_llama_strategy": "ridge_only_until_artifacts_are_repaired",
        }
    campaign_records = campaign.get("finals", [])
    queued_records = queued.get("finals", [])

    base = {
        "schema_version": SCHEMA_VERSION,
        "source_snapshot": str(DEFAULT_INPUT),
        "observed_at_utc": payload.get("updated_at_utc"),
        "validation_used_for_final_verdict": False,
        "selection_provenance": campaign.get("selection"),
        "missing_requirements": [],
    }
    if campaign.get("failed") or queued.get("failed"):
        return {
            **base,
            "status": "failed",
            "verdict": "experiment_failed",
            "recommended_llama_strategy": "ridge_only_until_failure_is_resolved",
        }

    try:
        comparable_record = find_record(campaign_records, "final-comparable-offset0")
        replication_record = find_record(campaign_records, "final-replication-offset28")
        if len(queued_records) > 1:
            raise ValueError("multiple legacy final records found")
        legacy_record = queued_records[0] if queued_records else None
    except ValueError as exc:
        return {
            **base,
            "status": "invalid",
            "verdict": "final_artifact_validation_failed",
            "error": str(exc),
            "recommended_llama_strategy": "ridge_only_until_artifacts_are_repaired",
        }

    missing = []
    if not campaign.get("complete"):
        missing.append("improved_campaign_COMPLETE")
    if not queued.get("complete"):
        missing.append("legacy_final_COMPLETE")
    if campaign.get("selection") is None:
        missing.append("selection.json")
    if campaign.get("selected_model") is None:
        missing.append("best-model/checkpoint_metadata.json")
    if campaign.get("protocol_hotfix") is None:
        missing.append("protocol-hotfix.json")
    if comparable_record is None:
        missing.append("final-comparable-offset0/final_summary.json")
    if replication_record is None:
        missing.append("final-replication-offset28/final_summary.json")
    if legacy_record is None:
        missing.append("legacy-final/final_summary.json")
    for label, record in (
        ("comparable", comparable_record),
        ("replication", replication_record),
        ("legacy", legacy_record),
    ):
        if record is not None and not isinstance(record.get("samples"), list):
            missing.append(f"{label}/final_samples.json")
        if record is not None and not isinstance(record.get("sample_manifest"), dict):
            missing.append(f"{label}/sample_manifest.json")

    base["missing_requirements"] = missing
    if missing:
        return {
            **base,
            "status": "blocked",
            "verdict": "pending_final_evidence",
            "recommended_llama_strategy": "pending_final_evidence",
            "progress": {
                "completed_grid_arms": sum(
                    row.get("status") == "complete" for row in campaign.get("grid", [])
                ),
                "total_grid_arms": 10,
                "active_grid_arm": next(
                    (
                        {
                            "name": row.get("name"),
                            "step": row.get("step"),
                            "total_steps": row.get("total_steps"),
                        }
                        for row in campaign.get("grid", [])
                        if row.get("status") == "running"
                    ),
                    None,
                ),
            },
        }

    try:
        validate_provenance(
            campaign["selection"],
            campaign["selected_model"],
            campaign["protocol_hotfix"],
            comparable_record,
            replication_record,
            legacy_record,
        )
        comparable = analyze_record(
            "improved comparable offset 0", comparable_record, expected_offset=0
        )
        replication = analyze_record(
            "improved replication offset 28", replication_record, expected_offset=28
        )
        legacy = analyze_record(
            "legacy r8 alpha 0.25 offset 0", legacy_record, expected_offset=0
        )
        if set(comparable["sample_ids"]) & set(replication["sample_ids"]):
            raise ValueError("improved comparable and replication final samples overlap")
        tuned_vs_legacy = compare_candidates(
            comparable, legacy, "improved comparable minus legacy residual"
        )
    except ValueError as exc:
        return {
            **base,
            "status": "invalid",
            "verdict": "final_artifact_validation_failed",
            "error": str(exc),
            "recommended_llama_strategy": "ridge_only_until_artifacts_are_repaired",
        }

    both_confirmed = all(
        record["verdict_vs_ridge"] == "significantly_better"
        for record in (comparable, replication)
    )
    both_directionally_better = all(
        record["residual_kl32"] < record["ridge_kl32"]
        for record in (comparable, replication)
    )
    beats_legacy = tuned_vs_legacy["left_significantly_better"]
    if both_confirmed and beats_legacy:
        verdict = "confirmed_generalization_and_improvement_over_legacy"
        recommendation = "ridge_plus_selected_tuned_linear_residual"
    elif both_confirmed:
        verdict = "confirmed_generalization_not_better_than_legacy"
        recommendation = "ridge_plus_simpler_legacy_rank8_alpha025_residual"
    elif both_directionally_better:
        verdict = "directionally_positive_not_confirmed"
        recommendation = "ridge_only_until_stronger_final_evidence"
    else:
        verdict = "tuned_residual_does_not_generalize"
        recommendation = "ridge_only"

    return {
        **base,
        "status": "complete",
        "verdict": verdict,
        "recommended_llama_strategy": recommendation,
        "acceptance_rules": {
            "generalizes_vs_static_ridge": "paired 95% CI below zero on both disjoint improved finals",
            "beats_legacy": "paired 95% CI below zero on the shared offset-0 final samples",
            "validation_separation": "validation is provenance only and never enters the final verdict",
        },
        "generalizes_vs_static_ridge": both_confirmed,
        "beats_legacy_residual": beats_legacy,
        "finals": {
            "improved_comparable": public_record(comparable),
            "improved_replication": public_record(replication),
            "legacy_comparable": public_record(legacy),
        },
        "improved_vs_legacy": tuned_vs_legacy,
    }


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Qwen3-30B tuned-NN final acceptance",
        "",
        f"**Status:** `{result['status']}`  ",
        f"**Verdict:** `{result['verdict']}`  ",
        f"**Llama strategy:** `{result['recommended_llama_strategy']}`",
        "",
        "Validation selection is kept separate and is never used as final evidence.",
    ]
    if result["status"] == "blocked":
        lines.extend(
            [
                "",
                "## Blockers",
                "",
                *[f"- `{item}`" for item in result["missing_requirements"]],
                "",
                f"Grid progress: {result['progress']['completed_grid_arms']}/{result['progress']['total_grid_arms']}",
            ]
        )
        active = result["progress"].get("active_grid_arm")
        if active:
            lines.append(
                f"Active: `{active['name']}` step {active['step']}/{active['total_steps']}"
            )
    elif result["status"] == "complete":
        lines.extend(
            [
                "",
                "## Untouched final results",
                "",
                "| Final | Ridge KL32 | Residual KL32 | Reduction | Paired 95% CI | Verdict |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for record in result["finals"].values():
            delta = record["residual_minus_ridge"]
            lines.append(
                f"| {record['label']} | {record['ridge_kl32']:.6f} | "
                f"{record['residual_kl32']:.6f} | "
                f"{100 * record['relative_kl32_reduction_vs_ridge']:.2f}% | "
                f"[{delta['ci95_low']:.6f}, {delta['ci95_high']:.6f}] | "
                f"{record['verdict_vs_ridge']} |"
            )
        comparison = result["improved_vs_legacy"]["left_minus_right"]
        lines.extend(
            [
                "",
                "## Improved versus legacy on the shared final set",
                "",
                f"Mean delta: {comparison['mean']:.6f}; paired 95% CI "
                f"[{comparison['ci95_low']:.6f}, {comparison['ci95_high']:.6f}].",
            ]
        )
    elif result.get("error"):
        lines.extend(["", "## Error", "", f"`{result['error']}`"])
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    payload = json.loads(args.input.read_text())
    result = analyze(payload)
    result["source_snapshot"] = str(args.input.resolve())
    atomic_write(args.json_output, json.dumps(result, indent=2, sort_keys=True) + "\n")
    atomic_write(args.markdown_output, markdown(result))
    print(json.dumps({"status": result["status"], "verdict": result["verdict"]}))
    return 2 if args.require_complete and result["status"] != "complete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
