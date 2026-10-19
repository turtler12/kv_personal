#!/usr/bin/env python3
"""Summarize an exact Lily-protocol Qwen3 1.7B→8B quality reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compare_serving_quality_to_lily import canonical_rows

CANONICAL_TO_RUNTIME = {
    "hellaswag_chat": "hellaswag",
    "piqa_chat": "piqa",
    "arc_challenge_chat": "arc_challenge",
    "quality_d50q10_chat": "quality_d50q10_abcd",
    "contractnli_d50q10_chat": "contractnli_d50q10_abcd",
    "bamboo_paperqa_16k_chat": "bamboo_paperqa_16k_abcd",
    "longhealth_test_chat": "longhealth_test_abcd",
    "longbench2_28k_chat": "longbench2_28k_abcd",
}
ARM_KEYS = {
    "source": "A->A",
    "target": "B->B",
}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    start = text.find("{")
    if start < 0:
        raise ValueError(f"{path} contains no JSON payload")
    payload = json.loads(text[start:])
    if payload.get("command") != "evaluate-benchmark":
        raise ValueError(f"{path} is not an evaluate-benchmark result")
    return list(payload["rows"])


def summarize(result_dir: Path, report: Path) -> dict[str, Any]:
    observed = {
        row["benchmark"]: row
        for filename in ("short-off.json", "long-off.json")
        for row in _load_rows(result_dir / filename)
    }
    canonical = canonical_rows(report)
    expected_runtime = set(CANONICAL_TO_RUNTIME.values())
    if set(observed) != expected_runtime:
        raise ValueError(
            f"benchmark sets differ: observed-only={sorted(set(observed) - expected_runtime)}, "
            f"missing={sorted(expected_runtime - set(observed))}"
        )

    rows: list[dict[str, Any]] = []
    exact = 0
    for canonical_key, runtime_key in CANONICAL_TO_RUNTIME.items():
        reference = canonical[canonical_key]
        current = observed[runtime_key]
        arms: dict[str, Any] = {}
        arm_result_keys = {
            **ARM_KEYS,
            "mapped": (
                "A->B(ctx)@file:G2n8sup1k"
                if runtime_key.endswith("_abcd")
                else "A->B@file:G2n8sup1k"
            ),
        }
        for arm, result_key in arm_result_keys.items():
            value = float(current[result_key])
            expected = float(reference[arm])
            matches = round(value, 3) == expected
            exact += int(matches)
            arms[arm] = {
                "observed": value,
                "lily": expected,
                "delta": value - expected,
                "exact": matches,
                "ci": list(map(float, current[f"{result_key}_ci"])),
            }
        rows.append(
            {
                "benchmark": runtime_key,
                "label": reference["label"],
                "n": int(current["n"]),
                "lily_n": int(reference["n"]),
                "arms": arms,
            }
        )

    comparisons = len(rows) * 3
    return {
        "schema_version": 1,
        "verdict": {
            "exact_reproduction": exact == comparisons,
            "exact_comparisons": exact,
            "comparisons": comparisons,
        },
        "protocol": {
            "source": "Qwen3-1.7B",
            "target": "Qwen3-8B",
            "mapper": "G2n8-sup1k (rc-8660e1807241)",
            "short": {"option_format": "text", "examples": 500},
            "long": {"option_format": "letters", "transfer_split": "ctx", "examples_cap": 500},
            "lily_report": str(report),
        },
        "rows": rows,
    }


def markdown(doc: dict[str, Any]) -> str:
    verdict = doc["verdict"]
    status = "exactly reproduces" if verdict["exact_reproduction"] else "does not exactly reproduce"
    lines = [
        "# Lily-protocol quality reproduction",
        "",
        f"**Verdict: this run {status} Lily's canonical thinking-off quality table.**",
        "",
        "| benchmark | n | 1.7B observed / Lily | mapped observed / Lily | 8B observed / Lily |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in doc["rows"]:
        values = []
        for arm in ("source", "mapped", "target"):
            item = row["arms"][arm]
            values.append(f"{item['observed']:.3f} / {item['lily']:.3f} ({item['delta']:+.3f})")
        lines.append(f"| {row['label']} | {row['n']} | {values[0]} | {values[1]} | {values[2]} |")
    lines.extend(
        [
            "",
            f"Exact score matches: **{verdict['exact_comparisons']}/{verdict['comparisons']}** source, mapped, and target cells.",
            "",
            "Short QA uses text option scoring with 500 items. Long QA uses letter scoring, context-only transfer, and Lily's full available item counts under a 500-item cap.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--lily-report", type=Path, default=Path("reports/1016_canonical_generic_map.md"))
    args = parser.parse_args()
    doc = summarize(args.result_dir, args.lily_report)
    json_path = args.result_dir / "comparison.json"
    md_path = args.result_dir / "README.md"
    json_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    md_path.write_text(markdown(doc))
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
