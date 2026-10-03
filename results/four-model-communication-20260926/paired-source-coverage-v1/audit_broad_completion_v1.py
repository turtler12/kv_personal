"""Replay one completed DEV arm without inventing a two-arm comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieved-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    publisher = here / "run_comparison.py"
    assert hashlib.sha256(publisher.read_bytes()).hexdigest() == (
        "15d936055ef6234906132d41b700ec93436c48deb6f6aac56d7f5c282175fdd3"
    )
    spec = importlib.util.spec_from_file_location("coverage_publisher_audit", publisher)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    frozen = {name: runner._frozen(value) for name, value in runner.FROZEN_FILES.items()}
    runner._validate_reference(frozen)
    comparator = runner._load(
        "coverage_comparator_audit",
        runner._binding(
            here / "compare_arms.py",
            (runner.COMPARATOR_SHA256, runner.COMPARATOR_BYTES),
        ),
    )
    scorer = runner._load("coverage_scorer_audit", frozen["scorer"])
    validator = runner._load("coverage_runtime_audit", frozen["runtime_validate"])
    contract = runner._read(Path(frozen["decision_contract"]["path"]))
    fixed_ids, gates = comparator._contract(contract)
    protocol = runner._read(Path(frozen["protocol"]["path"]))
    selection = runner._read(Path(frozen["selection"]["path"]))
    tokenization = runner._read(Path(frozen["tokenization"]["path"]))
    config = runner._read(Path(frozen["runtime_config"]["path"]))
    root = args.retrieved_root.resolve()
    directory = root / "evaluate-broad-v1"
    records = {"protocol": runner._protocol("broad")}
    for key, path in {
        "evaluation_plan": directory / "evaluation-plan.json",
        "result": directory / "result.json",
        "done": directory / "DONE.json",
        "exit": root / "evaluate-broad-v1.exit.json",
        "release": root / "evaluate-broad-v1-release.json",
        "raw_rows": directory / "raw-rows.jsonl",
        "score": directory / "score.json",
    }.items():
        records[key] = runner._binding(path)
    assert records["protocol"]["sha256"] == (
        "3b383912af086111ef29c97f6c9aa34e90e1b2c585af2427dd588adf5bb24c52"
    )
    rows = comparator._jsonl(records["raw_rows"], "broad raw rows")
    assert len(rows) == 384
    execution = comparator._evaluation_evidence(
        validator, "broad", records, rows, tokenization, frozen,
        config["models"]["phi3"]["artifact_manifest"]["manifest_sha256"],
    )
    validated = scorer.validate_rows(protocol, selection, tokenization, rows)
    replay = scorer.score_rows(protocol, selection, tokenization, rows)
    assert replay == runner._read(directory / "score.json")
    result = runner._read(directory / "result.json")
    assert result["final_cleanup"]["strict_zero_required"] is True
    assert result["final_cleanup"]["reserved_after_cleanup"] == 0
    cases = [case["id"] for case in selection["cases"]]
    indexed = {case["case_id"]: case for case in replay["cases"]}
    assert len(cases) == len(set(cases)) == len(indexed) == 32
    assert set(cases) == set(indexed)
    assert [case["case_id"] for case in replay["cases"] if case["native_valid"]] == fixed_ids
    variants = ("original", "counterfactual")
    counts = {
        arm: {
            variant: sum(comparator._success(validated, case, arm, variant) for case in cases)
            for variant in variants
        }
        for arm in ("mapped", "split_native", "source_zero")
    }
    both = sum(
        all(comparator._success(validated, case, "mapped", variant) for variant in variants)
        for case in cases
    )
    rs = [comparator._finite(indexed[case]["R"], case) for case in fixed_ids]
    criteria = {
        "native_full_split_parity": all(case["native_full_parity"]["valid"] for case in indexed.values()),
        "broad_both_variants_exact_eos_pairs": both >= gates["both_variants_exact_eos_pairs_min"],
        "broad_positive_R_count": sum(value > 0 for value in rs) >= gates["sensitivity_positive_R_count_min"],
        "median_broad_R": statistics.median(rs) >= gates["median_sensitivity_R_min"],
        "source_zero_exact_eos_per_variant": all(value <= gates["source_zero_exact_eos_per_variant_max"] for value in counts["source_zero"].values()),
    }
    audit = {
        "schema": "paired-source-coverage-single-arm-completion-audit/v1",
        "arm": "broad", "runtime_validations": 384,
        "saved_score_equals_frozen_replay": True,
        "counts_exact_eos": counts, "both_variants_exact_eos_pairs": both,
        "R": {"positive_count": sum(value > 0 for value in rs), "median": statistics.median(rs)},
        "absolute_development_criteria": criteria,
        "failed_absolute_criteria": [key for key, passed in criteria.items() if not passed],
        "comparative_criteria_pending": True,
        "execution": execution, "input_bindings": records,
        "frozen_bindings": frozen,
        "reused_development_data": True,
        "quality_certified": False, "promotion_allowed": False,
    }
    runner._write(args.output, audit)
    print(json.dumps({key: value for key, value in audit.items() if not key.endswith("bindings")}, indent=2))


if __name__ == "__main__":
    main()
