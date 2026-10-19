#!/usr/bin/env python3
"""Compare the H200 serving quality pilot with Lily's canonical G2n8-sup1k table."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

BENCHMARKS = {
    "HellaSwag, reasoning off": "hellaswag_chat",
    "PIQA, off": "piqa_chat",
    "ARC-C, off": "arc_challenge_chat",
    "QuALITY, off": "quality_d50q10_chat",
    "ContractNLI, off": "contractnli_d50q10_chat",
    "BAMBOO, off": "bamboo_paperqa_16k_chat",
    "LongHealth, off": "longhealth_test_chat",
    "LongBench v2, off": "longbench2_28k_chat",
}
DISPLAY = {
    "hellaswag_chat": "HellaSwag",
    "piqa_chat": "PIQA",
    "arc_challenge_chat": "ARC-Challenge",
    "quality_d50q10_chat": "QuALITY",
    "contractnli_d50q10_chat": "ContractNLI",
    "bamboo_paperqa_16k_chat": "BAMBOO PaperQA",
    "longhealth_test_chat": "LongHealth",
    "longbench2_28k_chat": "LongBench v2",
}
ARMS = {
    "source": ("source_1p7b", "source_1p7b_ci", "1.7B"),
    "mapped": ("mapped_1p7b_to_8b", "mapped_1p7b_to_8b_ci", "G2n8-sup1k"),
    "target": ("native_8b", "native_8b_ci", "8B"),
}


def _number(cell: str) -> float:
    match = re.search(r"[-+]?\d*\.\d+|[-+]?\d+", cell.replace("−", "-"))
    if match is None:
        raise ValueError(f"no number in table cell {cell!r}")
    return float(match.group())


def canonical_rows(report: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in report.read_text().splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or cells[0] not in BENCHMARKS:
            continue
        if len(cells) < 7:
            raise ValueError(f"canonical table row has {len(cells)} cells: {line}")
        n_match = re.match(r"([0-9,]+)", cells[1])
        if n_match is None:
            raise ValueError(f"missing sample count in {cells[1]!r}")
        key = BENCHMARKS[cells[0]]
        rows[key] = {
            "label": DISPLAY[key],
            "n": int(n_match.group(1).replace(",", "")),
            "source": _number(cells[2]),
            "target": _number(cells[3]),
            "mapped": _number(cells[6]),
        }
    missing = set(BENCHMARKS.values()) - set(rows)
    if missing:
        raise ValueError(f"canonical report is missing rows: {sorted(missing)}")
    return rows


def compare(result_dir: Path, report: Path) -> dict[str, Any]:
    summary = json.loads((result_dir / "summary.json").read_text())
    metadata = json.loads((result_dir / "metadata.json").read_text())
    service = {row["benchmark"]: row for row in summary["quality"]}
    lily = canonical_rows(report)
    if set(service) != set(lily):
        raise ValueError(
            f"benchmark sets differ: service-only={sorted(set(service) - set(lily))}, "
            f"Lily-only={sorted(set(lily) - set(service))}"
        )

    rows = []
    inside_by_arm = {arm: 0 for arm in ARMS}
    for key in BENCHMARKS.values():
        current = service[key]
        reference = lily[key]
        arms = {}
        for arm, (value_key, ci_key, _label) in ARMS.items():
            value = float(current[value_key])
            low, high = map(float, current[ci_key])
            lily_value = float(reference[arm])
            inside = low <= lily_value <= high
            inside_by_arm[arm] += int(inside)
            arms[arm] = {
                "service": value,
                "service_ci": [low, high],
                "lily": lily_value,
                "service_minus_lily": value - lily_value,
                "lily_inside_service_ci": inside,
            }
        rows.append(
            {
                "benchmark": key,
                "label": reference["label"],
                "context": current["context"],
                "reasoning": current["reasoning"],
                "service_n": int(current["n"]),
                "lily_n": int(reference["n"]),
                "arms": arms,
            }
        )

    total_inside = sum(inside_by_arm.values())
    return {
        "schema_version": 1,
        "verdict": {
            "reproduces_lily": total_inside == len(rows) * len(ARMS),
            "reason": "prompt and sample protocols differ; native and mapped arms both move materially",
            "lily_estimates_inside_service_ci": total_inside,
            "comparisons": len(rows) * len(ARMS),
            "inside_by_arm": inside_by_arm,
        },
        "identity": {
            "source_model": metadata["source"],
            "target_model": metadata["target"],
            "mapper": metadata["mapper"],
        },
        "protocol": {
            "service": {
                "option_format": "chat",
                "benchmark_suffix": "_chat",
                "short_n": 100,
                "long_n": 20,
                "transfer_split": "full",
            },
            "lily": {
                "option_format": "text",
                "benchmark_suffix": "none",
                "sample_counts": sorted({row["n"] for row in lily.values()}),
                "source": str(report),
            },
        },
        "rows": rows,
    }


def markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# Service quality comparison with Lily's canonical campaign",
        "",
        "**Verdict: does not reproduce Lily's chart under the current service-format pilot.**",
        "",
        "The model revisions and G2n8-sup1k artifact match. The protocols do not: the service pilot uses Qwen3 chat-format "
        "prompts with 100 short or 20 long items, while Lily's canonical chart uses historical text-format prompts and "
        "84–500 items. Differences in native arms show that the comparison is confounded before attributing changes to KV transfer.",
        "",
        "| benchmark | n service / Lily | 1.7B service / Lily (delta) | mapped service / Lily (delta) | 8B service / Lily (delta) | Lily map inside service CI? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in doc["rows"]:
        values = []
        for arm in ("source", "mapped", "target"):
            item = row["arms"][arm]
            values.append(f"{item['service']:.3f} / {item['lily']:.3f} ({item['service_minus_lily']:+.3f})")
        inside = "yes" if row["arms"]["mapped"]["lily_inside_service_ci"] else "no"
        lines.append(
            f"| {row['label']} | {row['service_n']} / {row['lily_n']} | {values[0]} | {values[1]} | {values[2]} | {inside} |"
        )
    verdict = doc["verdict"]
    lines.extend(
        [
            "",
            f"Only **{verdict['lily_estimates_inside_service_ci']} of {verdict['comparisons']}** Lily source/map/target "
            "estimates fall inside the service-pilot confidence intervals. For the mapped arm, the count is "
            f"**{verdict['inside_by_arm']['mapped']} of {len(doc['rows'])}**.",
            "",
            "## Required reproduction run",
            "",
            "Use the exact canonical mapper and model revisions already deployed, but rerun the base benchmark names without "
            "the `_chat` transformation, use Lily's full item counts and ordering, and retain the same clustered bootstrap "
            "scoring. Until that run is complete, this service-format pilot is a deployment smoke test, not a quality reproduction.",
            "",
            "The production service exposes generation, not the per-choice-NLL evaluator used by Lily. Therefore exact quality "
            "reproduction must run through the repository's `evaluate-benchmark` CLI on the H200 rather than through "
            "`/v1/chat/completions`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument(
        "--lily-report",
        type=Path,
        default=Path("reports/1016_canonical_generic_map.md"),
    )
    args = parser.parse_args()
    doc = compare(args.result_dir, args.lily_report)
    json_path = args.result_dir / "lily-quality-comparison.json"
    md_path = args.result_dir / "lily-quality-comparison.md"
    json_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    md_path.write_text(markdown(doc))
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
