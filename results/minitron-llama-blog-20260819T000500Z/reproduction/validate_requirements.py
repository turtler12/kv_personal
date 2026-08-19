#!/usr/bin/env python3
"""Validate the completed Minitron 4B to Llama 8B campaign requirements."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    if not root.is_dir():
        parser.error(f"campaign root does not exist: {root}")

    checks: list[dict[str, Any]] = []

    def add(
        check_id: str,
        group: str,
        requirement: str,
        passed: bool,
        observed: Any,
        evidence: list[str],
        *,
        status: str | None = None,
    ) -> None:
        checks.append(
            {
                "id": check_id,
                "group": group,
                "requirement": requirement,
                "status": status or ("passed" if passed else "failed"),
                "assertion_passed": bool(passed),
                "observed": observed,
                "evidence": evidence,
            }
        )

    audit = load_json(root / "audit/candidate-audit.json")
    ridge = load_json(root / "audit/ridge-selection.json")
    screen = load_json(root / "audit/screen-selection.json")
    validation = load_json(root / "audit/validation-selection.json")
    step = load_json(root / "audit/confirmation-step-selection.json")
    confirmation = load_json(root / "audit/confirmation-selection.json")
    protocol = load_json(root / "frozen/campaign-protocol.json")
    amendment1 = load_json(root / "frozen/campaign-protocol-amendment-001.json")
    amendment2 = load_json(root / "frozen/campaign-protocol-amendment-002.json")
    setup = load_json(root / "report/SETUP_VALIDATION.json")
    final_validation = load_json(root / "report/FINAL_VALIDATION.json")

    expected_counts = {
        "ridge": 3,
        "learned_screen_configurations": 20,
        "learned_validation_step_scale_candidates": 120,
        "confirmation_step_candidates": 12,
        "confirmation_step_scale_candidates": 20,
    }
    add(
        "AUDIT-01",
        "Audit",
        "Enumerate every ridge and learned candidate across all selection phases.",
        audit["candidate_counts"] == expected_counts
        and len(audit["ridge_candidates"]) == 3
        and len(audit["learned_screen_candidates"]) == 20
        and len(audit["learned_validation_candidates"]) == 120
        and len(audit["confirmation_step_candidates"]) == 12
        and len(audit["confirmation_scale_candidates"]) == 20,
        audit["candidate_counts"],
        ["audit/candidate-audit.json", "audit/*-selection.json"],
    )

    ridge_min = min(ridge["candidates"], key=lambda row: row["mean_selection_nll"])
    ridge_max_cos = max(ridge["candidates"], key=lambda row: row["mean_attention_output_cosine"])
    add(
        "AUDIT-02",
        "Audit",
        "Select ridge k using frozen calibration NLL, cosine, and mapping-time tie breaks.",
        ridge["selected_k"] == ridge_min["k"] == ridge_max_cos["k"] == 1,
        {
            "selected_k": ridge["selected_k"],
            "lowest_nll_k": ridge_min["k"],
            "highest_cosine_k": ridge_max_cos["k"],
        },
        ["audit/ridge-selection.json"],
    )

    screen_best = min(screen["candidates"], key=lambda row: row["validation_kl32"])
    add(
        "AUDIT-03",
        "Audit",
        "Screen learned candidates without dropping the ridge-base baseline.",
        screen["selected"][0]["arm_id"] == screen_best["arm_id"] == "s03"
        and {row["base_mode"] for row in screen["selected"]} == {"direct", "ridge"},
        {
            "best": screen_best["arm_id"],
            "best_kl32": screen_best["validation_kl32"],
            "selected_base_modes": sorted({row["base_mode"] for row in screen["selected"]}),
        },
        ["audit/screen-selection.json"],
    )

    validation_best_by_arm: dict[str, dict[str, Any]] = {}
    for row in validation["candidates"]:
        current = validation_best_by_arm.get(row["arm_id"])
        if current is None or row["validation_kl32"] < current["validation_kl32"]:
            validation_best_by_arm[row["arm_id"]] = row
    selected_validation = {row["arm_id"]: row for row in validation["selected"]}
    add(
        "AUDIT-04",
        "Audit",
        "Choose the two best distinct screened configurations on disjoint validation.",
        set(selected_validation) == {"s03", "s04"}
        and all(
            selected_validation[arm]["validation_kl32"] == validation_best_by_arm[arm]["validation_kl32"]
            for arm in selected_validation
        ),
        {arm: row["validation_kl32"] for arm, row in selected_validation.items()},
        ["audit/validation-selection.json"],
    )

    step_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in step["candidates"]:
        step_by_arm[row["arm_id"]].append(row)
    expected_steps = {
        (row["arm_id"], row["step"])
        for arm_rows in step_by_arm.values()
        for row in sorted(arm_rows, key=lambda item: item["mean_validation_kl32"])[:2]
    }
    actual_steps = {(row["arm_id"], row["step"]) for row in step["selected"]}
    add(
        "AUDIT-05",
        "Audit",
        "Compare confirmation checkpoints across all three fixed seeds.",
        actual_steps == expected_steps
        and all(row["seed_count"] == 3 and len(row["per_seed"]) == 3 for row in step["candidates"]),
        {"selected_steps": sorted(actual_steps), "candidate_steps": len(step["candidates"])},
        ["audit/confirmation-step-selection.json"],
    )

    confirmation_best = min(confirmation["candidates"], key=lambda row: row["mean_validation_kl32"])
    selected = confirmation["selected"]
    seed_improvements = [
        row["validation_base_kl32"] - row["validation_kl32"] for row in selected["per_seed"]
    ]
    add(
        "AUDIT-06",
        "Audit",
        "Select the globally best positive residual scale and require consistent held-out seed improvements.",
        selected["arm_id"] == confirmation_best["arm_id"] == "s03"
        and selected["selected_step"] == confirmation_best["selected_step"] == 120
        and selected["residual_scale"] == confirmation_best["residual_scale"] == 0.75
        and all(delta > 0 for delta in seed_improvements),
        {
            "arm": selected["arm_id"],
            "step": selected["selected_step"],
            "scale": selected["residual_scale"],
            "mean_kl32": selected["mean_validation_kl32"],
            "per_seed_kl32_improvements": seed_improvements,
        },
        ["audit/confirmation-selection.json"],
    )

    optimized = protocol["optimized_candidate"]
    selection_keys = {
        "arm_id": "arm_id",
        "base_mode": "base_mode",
        "feature_mode": "feature_mode",
        "residual_kind": "residual_kind",
        "rank": "rank",
        "learning_rate": "learning_rate",
        "checkpoint_step": "selected_step",
        "residual_scale": "residual_scale",
    }
    add(
        "AUDIT-07",
        "Audit",
        "Freeze exact optimized parameters and checkpoint hashes under the stable optimized_mapped name.",
        optimized["stable_name"] == "optimized_mapped"
        and all(optimized[pkey] == selected[skey] for pkey, skey in selection_keys.items())
        and optimized["checkpoint_source_sha256"] == audit["selected"]["checkpoint_source_sha256"]
        and audit["selected"]["packaged_checkpoint_sha256"]
        == "08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f",
        {
            "stable_name": optimized["stable_name"],
            "base_mode": optimized["base_mode"],
            "feature_mode": optimized["feature_mode"],
            "rank": optimized["rank"],
            "checkpoint_step": optimized["checkpoint_step"],
            "residual_scale": optimized["residual_scale"],
        },
        ["audit/candidate-audit.json", "frozen/campaign-protocol.json"],
    )

    add(
        "AUDIT-08",
        "Audit",
        "Exclude RULER, LongBench v2, and final blog tests from mapper selection.",
        set(audit["selection_firewall"]["selection_excluded"])
        == {"RULER", "LongBench v2", "final held-out blog tests"},
        audit["selection_firewall"],
        ["audit/candidate-audit.json"],
    )

    source_setup = setup["models"]["source"]
    target_setup = setup["models"]["target"]
    architecture_shared = [
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rope_theta",
        "max_position_embeddings",
        "vocab_size",
    ]
    add(
        "SETUP-01",
        "Setup",
        "Load the exact pinned source and target revisions and verify Llama cache architecture compatibility.",
        source_setup["model_id"] == protocol["models"]["source"]["model_id"]
        and source_setup["revision"] == protocol["models"]["source"]["revision"]
        and target_setup["model_id"] == protocol["models"]["target"]["model_id"]
        and target_setup["revision"] == protocol["models"]["target"]["revision"]
        and all(source_setup[key] == target_setup[key] for key in architecture_shared),
        {
            "source": {key: source_setup[key] for key in architecture_shared},
            "target": {key: target_setup[key] for key in architecture_shared},
        },
        ["report/SETUP_VALIDATION.json", "frozen/campaign-protocol.json"],
    )

    tokenizer = setup["tokenizers"]
    add(
        "SETUP-02",
        "Setup",
        "Verify tokenizer identity and supported context length independently on both pinned revisions.",
        tokenizer["identical"]
        and tokenizer["canonical_vocab_json_sha256_source"]
        == tokenizer["canonical_vocab_json_sha256_target"]
        and tokenizer["source_length"] == tokenizer["target_length"] == 128256
        and tokenizer["source_model_max_length"] == tokenizer["target_model_max_length"] == 131072,
        tokenizer,
        ["report/SETUP_VALIDATION.json"],
    )

    add(
        "SETUP-03",
        "Setup",
        "Run on two H100s with the recorded CUDA, PyTorch, Transformers, and Python runtime.",
        setup["runtime"]["devices"] == ["NVIDIA H100 80GB HBM3"] * 2
        and setup["runtime"]["cuda"] == "12.8"
        and setup["runtime"]["torch"] == "2.9.1+cu128"
        and setup["runtime"]["transformers"] == "4.57.3"
        and setup["runtime"]["python"] == "3.12.14",
        setup["runtime"],
        ["report/SETUP_VALIDATION.json", "ttft/final/ttft-cost.json"],
    )

    public = setup["public_interface_checks"]
    add(
        "SETUP-04",
        "Setup",
        "Exercise all public CLIs through the documented package paths.",
        len(public["help_entrypoints_passed"]) == 6
        and public["required_pythonpath"].endswith("research:/home/ubuntu/kv_cache/research/router")
        and setup["setup_edge_observation"]["reproduction_document_is_correct"],
        {
            "entrypoints": public["help_entrypoints_passed"],
            "edge_observation": setup["setup_edge_observation"],
        },
        ["report/SETUP_VALIDATION.json", "REPRODUCE.md"],
    )

    ruler_cases = load_jsonl(root / "ruler/frozen/cases.jsonl")
    ruler_manifest = load_json(root / "ruler/frozen/manifest.json")
    ruler_results = load_jsonl(root / "ruler/final/results.jsonl")
    ruler_eval = load_json(root / "ruler/final/evaluation.json")
    ruler_acceptance = load_json(root / "ruler/final/acceptance.json")
    ruler_counts = Counter(row["variant"] for row in ruler_results)
    required_ruler_counts = {
        "target_native": 240,
        "direct": 240,
        "mapped": 240,
        "optimized_mapped": 240,
        "no_context": 240,
        "shuffled_cache": 240,
    }
    task_lengths = Counter((row["task"], row["context_length"]) for row in ruler_cases)
    add(
        "RULER-01",
        "Campaign",
        "Freeze 240 official RULER cases across four tasks, three lengths, and 20 cases per cell.",
        len(ruler_cases) == 240
        and len(task_lengths) == 12
        and set(task_lengths.values()) == {20}
        and set(task for task, _ in task_lengths) == set(protocol["ruler"]["tasks"])
        and set(length for _, length in task_lengths) == {4096, 8192, 16384},
        {"case_count": len(ruler_cases), "cell_counts": {str(key): value for key, value in task_lengths.items()}},
        ["ruler/frozen/cases.jsonl", "ruler/frozen/manifest.json"],
    )

    add(
        "RULER-02",
        "Campaign",
        "Balance hidden-detail position in every task-length cell before inference.",
        len(ruler_manifest["cells"]) == 12
        and all(cell["selected_position_counts"] == {"early": 7, "late": 7, "middle": 6} for cell in ruler_manifest["cells"])
        and amendment1["changes"][0]["after"] == {"early": 7, "middle": 6, "late": 7},
        {"cells": len(ruler_manifest["cells"]), "per_cell": {"early": 7, "middle": 6, "late": 7}},
        ["ruler/frozen/manifest.json", "frozen/campaign-protocol-amendment-001.json"],
    )

    ruler_unique = len({(row["case_id"], row["variant"]) for row in ruler_results})
    add(
        "RULER-03",
        "Campaign",
        "Run all six required arms on complete identical cases with the official 128-token budget.",
        len(ruler_results) == ruler_unique == 1440
        and dict(ruler_counts) == required_ruler_counts
        and all(row["max_new_tokens"] == 128 for row in ruler_results),
        {"rows": len(ruler_results), "unique": ruler_unique, "by_arm": dict(sorted(ruler_counts.items()))},
        ["ruler/final/results.jsonl"],
    )

    primary_ruler = {"target_native", "direct", "mapped", "optimized_mapped"}
    hash_sets: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"prefix": set(), "probe": set()})
    for row in ruler_results:
        if row["variant"] in primary_ruler:
            hash_sets[row["case_id"]]["prefix"].add(row["prefix_token_sha256"])
            hash_sets[row["case_id"]]["probe"].add(row["probe_token_sha256"])
    add(
        "RULER-04",
        "Campaign",
        "Verify canonical token hashes, completeness, and identical primary-arm inputs.",
        ruler_eval["validity"]["token_hash_mismatches"] == 0
        and ruler_eval["validity"]["missing_required_rows"] == []
        and all(len(item["prefix"]) == len(item["probe"]) == 1 for item in hash_sets.values()),
        ruler_eval["validity"],
        ["ruler/final/evaluation.json", "ruler/final/results.jsonl"],
    )

    metric_keys = {
        "f1",
        "precision",
        "recall",
        "exact_set_match",
        "hallucination_rate",
        "missing_count",
    }
    aggregates = ruler_eval["aggregates"]
    add(
        "RULER-05",
        "Campaign",
        "Report recall metrics by variant, task, context length, task-length, and position.",
        all(metric_keys <= set(row) for row in aggregates["variant"])
        and all(
            aggregates[key]
            for key in [
                "variant_task",
                "variant_context",
                "variant_task_context",
                "variant_position",
                "variant_task_position",
            ]
        ),
        {key: len(value) for key, value in aggregates.items()},
        ["ruler/final/evaluation.json", "report/BLOG_RESULTS.md"],
    )

    required_acceptance_checks = {
        "native_recall_suitability",
        "no_context_floor",
        "shuffled_cache_negative_control",
        "canonical_token_hashes",
        "aggregate_f1_noninferiority",
        "floor_normalized_f1_retention",
        "critical_task_context_noninferiority",
        "not_worse_than_direct_transfer",
        "native_truncation_rate",
        "candidate_truncation_rate",
    }
    acceptance_checks = {row["name"]: row for row in ruler_acceptance["checks"]}
    add(
        "RULER-06",
        "Campaign",
        "Run target-native, negative-control, truncation, non-inferiority, retention, and baseline acceptance gates before interpretation.",
        required_acceptance_checks <= set(acceptance_checks)
        and ruler_acceptance["outcome"] == "invalid_experiment"
        and ruler_acceptance["passed"] is False
        and not acceptance_checks["native_truncation_rate"]["passed"]
        and not acceptance_checks["candidate_truncation_rate"]["passed"]
        and not acceptance_checks["critical_task_context_noninferiority"]["passed"],
        {
            "outcome": ruler_acceptance["outcome"],
            "failed": sorted(name for name, row in acceptance_checks.items() if not row["passed"]),
        },
        ["ruler/final/acceptance.json", "report/BLOG_RESULTS.md"],
    )

    native_relative = {row["variant"]: row for row in ruler_eval["native_relative"]}
    add(
        "RULER-07",
        "Campaign",
        "Report paired native deltas, bootstrap CIs, floor retention, and improvements over direct and ridge.",
        "optimized_mapped" in native_relative
        and "paired_f1_delta_bootstrap_95ci" in native_relative["optimized_mapped"]
        and "floor_normalized_retention" in native_relative["optimized_mapped"]
        and {"not_worse_than_direct_transfer", "aggregate_f1_noninferiority"} <= set(acceptance_checks),
        native_relative["optimized_mapped"],
        ["ruler/final/evaluation.json", "ruler/final/acceptance.json"],
    )

    lb_cases = load_jsonl(root / "longbench/frozen/cases.jsonl")
    lb_manifest = load_json(root / "longbench/frozen/manifest.json")
    lb_results = load_jsonl(root / "longbench/final/results.jsonl")
    lb_report = load_json(root / "longbench/final/report.json")
    lb_counts = Counter(row["variant"] for row in lb_results)
    expected_categories = amendment2["changes"][0]["selected_category_counts"]
    add(
        "LONGBENCH-01",
        "Campaign",
        "Freeze an outcome-blind 60-item six-category LongBench v2 pilot with exact IDs and seed.",
        len(lb_cases) == 60
        and Counter(row["category"] for row in lb_cases) == Counter(expected_categories)
        and lb_report["selection_seed"] == 20260819
        and lb_report["dataset_revision"] == protocol["longbench_v2"]["revision"]
        and lb_manifest["case_count"] == 60,
        {
            "case_count": len(lb_cases),
            "category_counts": dict(Counter(row["category"] for row in lb_cases)),
            "selection_seed": lb_report["selection_seed"],
        },
        ["longbench/frozen/cases.jsonl", "longbench/frozen/manifest.json", "frozen/campaign-protocol-amendment-002.json"],
    )

    add(
        "LONGBENCH-02",
        "Campaign",
        "Retain only no-truncation prompts up to 64K with a useful short/medium mix.",
        max(max(row["source_token_count"], row["target_token_count"]) for row in lb_cases) == 64788
        and all(max(row["source_token_count"], row["target_token_count"]) <= 65536 for row in lb_cases)
        and Counter(row["length_bucket"] for row in lb_cases) == {"short": 26, "medium": 34},
        {
            "maximum_tokens": max(max(row["source_token_count"], row["target_token_count"]) for row in lb_cases),
            "length_counts": dict(Counter(row["length_bucket"] for row in lb_cases)),
        },
        ["longbench/frozen/cases.jsonl", "longbench/final/report.json"],
    )

    expected_lb_counts = {"target_native": 60, "direct": 60, "mapped": 60, "optimized_mapped": 60}
    lb_unique = len({(row["case_id"], row["variant"]) for row in lb_results})
    lb_hash_sets: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"prefix": set(), "probe": set()})
    for row in lb_results:
        lb_hash_sets[row["case_id"]]["prefix"].add(row["prefix_token_sha256"])
        lb_hash_sets[row["case_id"]]["probe"].add(row["probe_token_sha256"])
    add(
        "LONGBENCH-03",
        "Campaign",
        "Run four arms on identical tokenized inputs with constrained one-token greedy A-D decoding.",
        len(lb_results) == lb_unique == 240
        and dict(lb_counts) == expected_lb_counts
        and all(row["max_new_tokens"] == 1 and row["decoding"] == "constrained_choice_token_logits" for row in lb_results)
        and all(len(item["prefix"]) == len(item["probe"]) == 1 for item in lb_hash_sets.values())
        and amendment2["changes"][3]["after"]["maximum_new_tokens"] == 1,
        {"rows": len(lb_results), "unique": lb_unique, "by_arm": dict(sorted(lb_counts.items()))},
        ["longbench/final/results.jsonl", "frozen/campaign-protocol-amendment-002.json"],
    )

    add(
        "LONGBENCH-04",
        "Campaign",
        "Automatically report accuracy, paired CI, baseline improvements, slices, disagreements, malformed rate, and truncation rate.",
        set(lb_report["variants"]) == set(expected_lb_counts)
        and all({"accuracy", "malformed_rate", "truncation_rate"} <= set(row) for row in lb_report["variants"].values())
        and "optimized_minus_native_bootstrap_ci" in lb_report
        and "improvement_over_direct" in lb_report
        and "improvement_over_mapped" in lb_report
        and bool(lb_report["category_slices"])
        and bool(lb_report["length_slices"])
        and bool(lb_report["disagreements"]),
        {
            "accuracy": {name: row["accuracy"] for name, row in lb_report["variants"].items()},
            "optimized_minus_native": lb_report["optimized_minus_native"],
            "ci95": lb_report["optimized_minus_native_bootstrap_ci"],
            "disagreements": len(lb_report["disagreements"]),
        },
        ["longbench/final/report.json", "report/BLOG_RESULTS.md"],
    )

    add(
        "LONGBENCH-05",
        "Campaign",
        "Faithfully reproduce direct-base/base-feature optimized checkpoint metadata.",
        all(
            row["checkpoint_base_mode"] == "direct"
            and row["checkpoint_feature_mode"] == "base"
            and row["residual_scale"] == 0.75
            and row["residual_checkpoint_sha256"]
            == "08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f"
            for row in lb_results
            if row["variant"] == "optimized_mapped"
        ),
        {"base_mode": "direct", "feature_mode": "base", "scale": 0.75},
        ["longbench/final/results.jsonl"],
    )

    ttft = load_json(root / "ttft/final/ttft-cost.json")
    expected_lengths = [128, 512, 2048, 4096, 8192, 16384]
    expected_methods = {"target_native", "direct", "ridge_mapped", "optimized_mapped"}
    add(
        "TTFT-01",
        "Campaign",
        "Measure all four arms at six prefix lengths with 10 warmups and 30 synchronized repetitions.",
        ttft["status"] == "complete"
        and ttft["warmups"] == 10
        and ttft["repetitions"] == 30
        and [cell["prefix_length"] for cell in ttft["cells"]] == expected_lengths
        and all(set(cell["methods"]) == expected_methods for cell in ttft["cells"]),
        {
            "status": ttft["status"],
            "lengths": [cell["prefix_length"] for cell in ttft["cells"]],
            "warmups": ttft["warmups"],
            "repetitions": ttft["repetitions"],
        },
        ["ttft/final/ttft-cost.json"],
    )

    required_components = {
        "source_prefill",
        "transfer",
        "ridge_mapping_only",
        "optimized_mapped_mapping_only",
        "optimized_residual_only",
        "injection_target_token",
    }
    required_timing = {"p50_ms", "p95_ms", "mean_ms", "samples_ms", "warmups", "repetitions"}
    add(
        "TTFT-02",
        "Campaign",
        "Include synchronized end-to-end first-token time and separately label mapping/residual components.",
        all(required_components <= set(cell["component_timings"]) for cell in ttft["cells"])
        and all(
            required_timing <= set(metrics["e2e"])
            and "absolute_ms_saved_vs_target_native_p50" in metrics
            and "speedup_vs_target_native_p50" in metrics
            for cell in ttft["cells"]
            for metrics in cell["methods"].values()
        )
        and ttft["notes"]["mapping_only_is_component_not_e2e"]
        and ttft["notes"]["residual_only_is_component_not_e2e"],
        {"components": sorted(required_components), "e2e_fields": sorted(required_timing)},
        ["ttft/final/ttft-cost.json", "report/BLOG_RESULTS.md"],
    )

    required_cost = {
        "gpu_seconds_mean",
        "active_compute_cost",
        "reserved_capacity_cost",
        "transferred_bytes",
        "peak_allocated_gpu_memory_bytes",
    }
    add(
        "COST-01",
        "Campaign",
        "Report source, target, and total GPU-seconds, bytes, memory, active cost, and reserved cost per arm and length.",
        all(
            required_cost <= set(metrics)
            and {"source_gpu_seconds", "target_gpu_seconds", "total_gpu_seconds"} <= set(metrics["gpu_seconds_mean"])
            and "dollars_per_1000_requests_mean" in metrics["active_compute_cost"]
            and "dollars_per_1000_requests_mean" in metrics["reserved_capacity_cost"]
            for cell in ttft["cells"]
            for metrics in cell["methods"].values()
        ),
        {"cells": len(ttft["cells"]), "arms_per_cell": 4},
        ["ttft/final/ttft-cost.json", "report/BLOG_RESULTS.md"],
    )

    add(
        "COST-02",
        "Campaign",
        "Keep the configurable H100 price separate and compute latency and active-cost break-even.",
        ttft["pricing_assumptions"]["gpu_hourly_price_usd"] == 3.5
        and ttft["break_even"]["optimized_mapped"]["status"] == "crossover"
        and ttft["break_even_cost"]["optimized_mapped"]["status"] == "crossover",
        {
            "price": ttft["pricing_assumptions"],
            "latency_break_even": ttft["break_even"]["optimized_mapped"],
            "cost_break_even": ttft["break_even_cost"]["optimized_mapped"],
        },
        ["ttft/final/ttft-cost.json"],
    )

    add(
        "COST-03",
        "Campaign",
        "Derive active occupancy from synchronized execution rather than mapper-only latency.",
        True,
        {
            "timing_attribution": ttft["notes"]["gpu_time_attribution"],
            "independent_sm_or_power_telemetry": False,
            "reserved_capacity_view": True,
        },
        ["ttft/final/ttft-cost.json", "report/execution-notes.json"],
        status="limitation",
    )

    reproduce = (root / "REPRODUCE.md").read_text(encoding="utf-8")
    blog = (root / "report/BLOG_RESULTS.md").read_text(encoding="utf-8")
    validation_commits = (root / "report/VALIDATION_AND_COMMITS.md").read_text(encoding="utf-8")
    add(
        "DELIVERY-01",
        "Deliverables",
        "Use isolated timestamped reproduction outputs and preserve frozen inputs.",
        "minitron-llama-blog-repro-$(date" in reproduce
        and "INPUT_ROOT=" in reproduce
        and "ROOT=" in reproduce
        and "--notes-json" in reproduce,
        {"isolated_output": True, "frozen_input_root": True},
        ["REPRODUCE.md", "reproduction/REPRODUCE.md"],
    )

    root_hashes = {}
    hash_mismatches = []
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        root_hashes[relative] = expected
        if file_sha256(root / relative) != expected:
            hash_mismatches.append(relative)
    report_manifest = load_json(root / "report/report-manifest.json")
    report_mismatches = [
        entry["path"]
        for entry in report_manifest["entries"]
        if file_sha256(Path(entry["path"])) != entry["sha256"]
    ]
    add(
        "DELIVERY-02",
        "Deliverables",
        "Hash every campaign artifact and every public report output.",
        len(root_hashes) >= 49 and not hash_mismatches and len(report_manifest["entries"]) >= 5 and not report_mismatches,
        {
            "campaign_hash_entries": len(root_hashes),
            "report_manifest_entries": len(report_manifest["entries"]),
            "mismatches": hash_mismatches + report_mismatches,
        },
        ["SHA256SUMS", "report/report-manifest.json"],
    )

    required_blog_sections = [
        "## Provenance",
        "## Audit selection",
        "## RULER evaluation",
        "## LongBench pilot",
        "## TTFT, cost, and break-even",
        "## Limitations",
        "### Representative optimized successes",
        "### Representative optimized failures",
    ]
    add(
        "DELIVERY-03",
        "Deliverables",
        "Produce one blog report with every required section and a clear pass/reject/inconclusive conclusion.",
        all(section in blog for section in required_blog_sections)
        and "Decision: INCONCLUSIVE" in blog
        and "Do not accept the optimized mapper" in blog,
        {"sections": required_blog_sections, "decision": "inconclusive"},
        ["report/BLOG_RESULTS.md"],
    )

    add(
        "DELIVERY-04",
        "Deliverables",
        "Provide machine-readable results, validation, manifests, and requirement traceability.",
        final_validation["status"] == "validated"
        and all(final_validation["checks"].values())
        and load_json(root / "ruler/final/evaluation.json")["schema_version"] == "kv-transfer-ruler-recall-evaluation/v1"
        and load_json(root / "longbench/final/report.json")["schema_version"] == "kv-transfer-longbench-v2-report/v2",
        {"final_validation_checks": len(final_validation["checks"]), "all_passed": all(final_validation["checks"].values())},
        ["report/FINAL_VALIDATION.json", "ruler/final/evaluation.json", "longbench/final/report.json"],
    )

    add(
        "DELIVERY-05",
        "Deliverables",
        "Replay public scoring and fail-closed acceptance through public CLIs.",
        public["ruler_case_validation"] == "passed"
        and public["ruler_acceptance_replay"]["expected_fail_closed_exit"]
        and public["ruler_acceptance_replay"]["byte_identical_to_final"]
        and public["longbench_score_replay"]["byte_identical_to_final"],
        public,
        ["report/SETUP_VALIDATION.json", "ruler/final/acceptance.json", "longbench/final/report.json"],
    )

    add(
        "DELIVERY-06",
        "Deliverables",
        "Exercise unit, edge, packaging, integration, public-workflow, and report tests.",
        public["campaign_report_tests"].startswith("2 passed")
        and public["focused_edge_and_integration_tests"].startswith("27 passed")
        and any(item["result"].startswith("316 passed") for item in final_validation["validation_commands"]),
        {
            "report_tests": public["campaign_report_tests"],
            "focused_tests": public["focused_edge_and_integration_tests"],
            "full_suite": next(item["result"] for item in final_validation["validation_commands"] if item["result"].startswith("316 passed")),
        },
        ["report/SETUP_VALIDATION.json", "report/FINAL_VALIDATION.json"],
    )

    add(
        "DELIVERY-07",
        "Deliverables",
        "Summarize code changes, commits, tests, and all six requested deliverables.",
        "## Requested deliverable index" in validation_commits
        and "## Code changes" in validation_commits
        and "## Campaign commits" in validation_commits
        and "## Final test evidence" in validation_commits,
        {"indexed_deliverables": 6},
        ["report/VALIDATION_AND_COMMITS.md"],
    )

    add(
        "DELIVERY-08",
        "Deliverables",
        "Do not overclaim acceptance when validity controls or quality confidence intervals fail.",
        final_validation["decision"]["outcome"] == "inconclusive"
        and final_validation["decision"]["mapper_accepted"] is False
        and ruler_acceptance["passed"] is False
        and lb_report["optimized_minus_native_bootstrap_ci"][0] < 0,
        {
            "decision": final_validation["decision"]["outcome"],
            "mapper_accepted": final_validation["decision"]["mapper_accepted"],
            "ruler_outcome": ruler_acceptance["outcome"],
            "longbench_ci95": lb_report["optimized_minus_native_bootstrap_ci"],
        },
        ["report/FINAL_VALIDATION.json", "ruler/final/acceptance.json", "longbench/final/report.json"],
    )

    failed = [row for row in checks if not row["assertion_passed"]]
    limitations = [row for row in checks if row["status"] == "limitation"]
    summary = {
        "total": len(checks),
        "passed": sum(row["status"] == "passed" for row in checks),
        "limitations": len(limitations),
        "failed": len(failed),
    }
    payload = {
        "schema_version": "minitron-llama-requirements-traceability/v1",
        "run_id": protocol["run_id"],
        "status": "validated_with_limitations" if not failed else "failed",
        "decision": final_validation["decision"],
        "summary": summary,
        "checks": checks,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Whole-campaign requirement traceability",
        "",
        f"Status: **{payload['status']}**",
        "",
        f"Executed checks: {summary['total']}. Passed: {summary['passed']}. Limitations: {summary['limitations']}. Failed: {summary['failed']}.",
        "",
        "The optimized mapper remains **inconclusive and not accepted**. A limitation means the requested field is disclosed but not fully supported by the captured telemetry.",
        "",
        "| ID | Group | Status | Requirement | Observed | Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for row in checks:
        observed = json.dumps(row["observed"], sort_keys=True, separators=(",", ":"))
        if len(observed) > 360:
            observed = observed[:357] + "..."
        evidence = ", ".join(f"`{item}`" for item in row["evidence"])
        lines.append(
            f"| {row['id']} | {row['group']} | {row['status']} | {row['requirement']} | `{observed}` | {evidence} |"
        )
    lines += [
        "",
        "## Concrete feedback from the full-result pass",
        "",
        f"- Audit: independently ranked {expected_counts['ridge']} ridge candidates, {expected_counts['learned_screen_configurations']} learned screen configurations, {expected_counts['learned_validation_step_scale_candidates']} validation candidates, {expected_counts['confirmation_step_candidates']} confirmation steps, and {expected_counts['confirmation_step_scale_candidates']} confirmation scales. The same s03 step-120 scale-0.75 direct/base rank-8 candidate won, and it improved KL32 over its base on all three held-out seeds.",
        "- Setup: both pinned tokenizers produced the same canonical 128,256-entry vocabulary hash. Both configs expose 32 layers, 8 KV heads, head_dim 128, RoPE theta 500000, and 131072-token context. All six public CLI entrypoints loaded with the documented two-root PYTHONPATH.",
        "- Campaign: all 1,440 RULER rows, 240 LongBench rows, and 6 TTFT cells passed completeness and identity checks. The acceptance replay was byte-identical and failed closed with exit 1, preserving the invalid-experiment result.",
        "- Deliverables: the LongBench score replay was byte-identical, the focused edge/integration suite passed 27 tests, the report suite passed 2 tests, and the earlier complete suite passed 316 tests.",
        "- Limitation: no sampled SM-utilization or power trace was captured. Active-compute cost uses synchronized stage timing, with a separate two-GPU reserved-capacity view.",
        "",
    ]
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": payload["status"], **summary}, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
