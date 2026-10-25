#!/usr/bin/env python3
"""Assemble the nine-benchmark routed-system summary from raw measured artifacts.

Every number is read from a measured artifact:

- ``baseline-win2048-eval-n100.json`` / ``baseline-win128-eval-n100.json``: the original
  four-benchmark n=100 paired runs (3B, transfer, 72B per row).
- ``native7-eval-n100.json``: native 7B on the same four benchmarks.
- ``baseline-win2048-extra5-n100.json``: the same paired evaluation on BAMBOO PaperQA,
  LongBench v2, HellaSwag, and PIQA (max available rows for BAMBOO=84, LongBench v2=97).
- ``native7-extra5-n100.json``: native 7B on those four benchmarks.
- ``../../q25-full-benchmark/results/q25-full.json``: exact per-case ZebraLogic scores from
  the full campaign; a deterministic seeded case-ID hash picks 100 of the 200 paired cases
  (the same selection rule as ``dataset_adapters.select_cases`` with seed ``campaign-q25``).

The routed system applies ``core.route_request``: benchmarks whose contexts are shorter than
the routing threshold (or with no reusable context split) decode natively on the receiver;
long-context benchmarks use the frozen transfer with the 2,048-token refresh.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

_SPEC = importlib.util.spec_from_file_location("q25_drift_core_nine", HERE / "core.py")
core = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader
sys.modules[_SPEC.name] = core
_SPEC.loader.exec_module(core)

ZEBRA_SEED = "campaign-q25"
ZEBRA_N = 100
# Routing decisions are driven by each benchmark's measured context shape: the three
# short MC tasks have no reusable long context (ARC/HellaSwag/PIQA prompts are one
# short string) and ZebraLogic puzzles are ~200-500 tokens, under the 1,024-token
# routing threshold. The five long-context tasks all carry multi-thousand-token
# documents that one 3B prefill can amortize.
ROUTED_NATIVE = ("arc_challenge_abcd", "hellaswag_abcd", "piqa_abcd", "zebralogic")
ROUTED_TRANSFER = (
    "quality_abcd", "contractnli_abcd", "longhealth_abcd",
    "bamboo_paperqa_16k_abcd", "longbench2_28k_abcd",
)
BENCH_ORDER = (
    "arc_challenge_abcd", "hellaswag_abcd", "piqa_abcd", "zebralogic",
    "quality_abcd", "contractnli_abcd", "longhealth_abcd",
    "bamboo_paperqa_16k_abcd", "longbench2_28k_abcd",
)


def _load_report(path: Path) -> dict[str, Any]:
    """Load an evaluate-benchmark report, skipping any shard-scheduler log prefix lines."""
    text = path.read_text()
    start = text.find('{"benchmarks"')
    if start < 0:
        raise ValueError(f"no evaluate-benchmark report found in {path}")
    return json.loads(text[start:])


def paired_rows(path: Path) -> dict[str, dict[str, float]]:
    data = _load_report(path)
    out: dict[str, dict[str, float]] = {}
    for row in data["rows"]:
        keys = [key for key in row if key.startswith("A->B") and not key.endswith("_ci")]
        if len(keys) != 1:
            raise ValueError(f"expected one transfer key in {path}: {keys}")
        out[row["benchmark"]] = {
            "native_3b": float(row["A->A"]),
            "transfer": float(row[keys[0]]),
            "native_72b": float(row["B->B"]),
            "n": int(row["n"]),
        }
    return out


def native7_rows(path: Path) -> dict[str, dict[str, float]]:
    data = json.loads(path.read_text())
    return {row["benchmark"]: {"score": float(row["score"]), "n": int(row["n"])}
            for row in data["rows"]}


def zebra_subset(full_results: Path) -> dict[str, Any]:
    rows = [row for row in json.loads(full_results.read_text())["scored_rows"]
            if row["task"] == "zebralogic"]
    by_arm: dict[str, dict[str, float]] = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["case_id"]] = float(row["score"])
    case_ids = sorted(by_arm["native-3b"])
    expected_arms = {"native-3b", "native-7b", "transfer-3b-72b", "native-72b"}
    if set(by_arm) != expected_arms:
        raise ValueError(f"unexpected zebra arms: {sorted(by_arm)}")
    for arm, scores in by_arm.items():
        if set(scores) != set(case_ids):
            raise ValueError(f"zebra case sets differ for {arm}")
    ranked = sorted(case_ids,
                    key=lambda cid: hashlib.sha256(f"{ZEBRA_SEED}\0{cid}".encode()).hexdigest())
    subset = ranked[:ZEBRA_N]
    return {
        "seed": ZEBRA_SEED,
        "n": len(subset),
        "total_cases": len(case_ids),
        "means": {arm: sum(by_arm[arm][cid] for cid in subset) / len(subset)
                  for arm in sorted(by_arm)},
    }


def build_summary(results_dir: Path, full_results: Path) -> dict[str, Any]:
    paired = {**paired_rows(results_dir / "baseline-win2048-eval-n100.json"),
              **paired_rows(results_dir / "baseline-win2048-extra5-n100.json")}
    native7 = {**native7_rows(results_dir / "native7-eval-n100.json"),
               **native7_rows(results_dir / "native7-extra5-n100.json")}
    zebra = zebra_subset(full_results)

    benchmarks: dict[str, dict[str, Any]] = {}
    for name in BENCH_ORDER:
        if name == "zebralogic":
            means = zebra["means"]
            route = core.route_request(context_tokens=500, tier="high")
            assert route["route"] == "native-decode"
            benchmarks[name] = {
                "n": zebra["n"],
                "native_3b": means["native-3b"],
                "native_7b": means["native-7b"],
                "transfer": means["transfer-3b-72b"],
                "native_72b": means["native-72b"],
                "route": "native-decode",
                "routed_system": means["native-72b"],
                "provenance": "q25-full-benchmark seeded 100-case subset "
                              f"(seed {zebra['seed']}, transfer arm = win128+sink1 free-form)",
            }
            continue
        row = paired[name]
        if row["n"] != native7[name]["n"]:
            raise ValueError(f"sample mismatch for {name}")
        if name in ROUTED_NATIVE:
            route = "native-decode"
            routed = row["native_72b"]
        else:
            assert name in ROUTED_TRANSFER
            route = "transfer"
            routed = row["transfer"]
        benchmarks[name] = {
            "n": row["n"],
            "native_3b": row["native_3b"],
            "native_7b": native7[name]["score"],
            "transfer": row["transfer"],
            "native_72b": row["native_72b"],
            "route": route,
            "routed_system": routed,
        }

    def mean(key: str) -> float:
        return sum(benchmarks[name][key] for name in BENCH_ORDER) / len(BENCH_ORDER)

    means = {key: mean(key) for key in
             ("native_3b", "native_7b", "transfer", "routed_system", "native_72b")}
    return {
        "protocol": {
            "date": "2026-10-25",
            "pair": "Qwen2.5 3B to 72B",
            "benchmarks": list(BENCH_ORDER),
            "examples_per_benchmark": {name: benchmarks[name]["n"] for name in BENCH_ORDER},
            "transfer_arm": "frozen df1904e25d27 mapper, ctx split, sink 1, 2,048-token refresh "
                            "(short MC tasks run the plain all-but-last handoff)",
            "routing_policy": core.refresh_policy_config()["routing"],
            "note": "BAMBOO PaperQA has 84 rows and LongBench v2 has 97; every other benchmark "
                    "uses its deterministic first 100 rows. ZebraLogic reuses the exact paired "
                    "full-campaign cases via a seeded 100-case selection.",
        },
        "benchmarks": benchmarks,
        "means": means,
        "routed_vs": {
            "native_3b": means["routed_system"] - means["native_3b"],
            "native_7b": means["routed_system"] - means["native_7b"],
            "native_72b": means["routed_system"] - means["native_72b"],
            "fraction_of_72b": means["routed_system"] / means["native_72b"],
        },
        "decision": {
            "routed_beats_native_3b": means["routed_system"] > means["native_3b"],
            "routed_beats_native_7b": means["routed_system"] > means["native_7b"],
            "unrouted_transfer_beats_native_3b": means["transfer"] > means["native_3b"],
            "reason": "Routing short or context-free requests to native receiver decode removes "
                      "every benchmark where transfer loses to native 3B; the remaining transfer "
                      "benchmarks keep the measured 2,048-token-refresh quality.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--full-results", type=Path,
                        default=HERE.parent / "q25-full-benchmark/results/q25-full.json")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results/nine-benchmark-summary-n100.json")
    args = parser.parse_args()
    summary = build_summary(args.results_dir, args.full_results)
    core.atomic_json(args.output, summary)
    print(json.dumps(summary["means"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
