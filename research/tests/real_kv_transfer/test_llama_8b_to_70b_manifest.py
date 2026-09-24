from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

import router.research.real_kv_transfer.llama_8b_to_70b_manifest as manifest_module
from router.research.real_kv_transfer.llama_8b_to_70b_acceptance import (
    MANIFEST_SCHEMA_V2,
    build_acceptance_report,
)
from router.research.real_kv_transfer.llama_8b_to_70b_manifest import (
    BOOTSTRAP_SEED,
    _retention,
    build_final_manifest,
    build_final_manifest_v2,
    main,
    paired_bootstrap_retention_interval,
)
from router.research.real_kv_transfer.artifacts import sha256_file
from router.research.real_kv_transfer.functional_benchmark_runner import (
    token_ids_sha256,
)
from router.research.real_kv_transfer.longbench_v2 import stable_json_sha256
from router.research.real_kv_transfer.llama_8b_to_70b_saliency_controls import (
    SCHEMA_VERSION as CONTROLS_SCHEMA,
)
from router.research.real_kv_transfer.llama_8b_to_70b_saliency_longbench_v2 import (
    SCHEMA_VERSION as LONGBENCH_SCHEMA,
)
from router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair import (
    SCHEMA_VERSION as RULER_SCHEMA,
)

HASH = "a" * 64
OTHER_HASH = "b" * 64
LONGBENCH_CASE_CATEGORIES = (
    ["Single-Document QA"] * 15
    + ["Multi-Document QA"] * 15
    + ["Long In-context Learning"] * 15
    + ["Long-dialogue History Understanding"] * 7
    + ["Code Repository Understanding"] * 7
    + ["Long Structured Data Understanding"]
)
LONGBENCH_LENGTH_BUCKETS = ["short"] * 17 + ["medium"] * 43
RULER_TASKS = (
    "niah_multikey_1",
    "niah_multiquery",
    "niah_multivalue",
    "niah_single_2",
)


def _ruler_artifact() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    scored: list[dict[str, object]] = []
    case_ids = [f"ruler-{index:03d}" for index in range(80)]
    for index, case_id in enumerate(case_ids):
        for variant in ("target_native", "saliency_repaired_kv"):
            candidate = variant == "saliency_repaired_kv"
            rows.append(
                {
                    "case_id": case_id,
                    "task": RULER_TASKS[index // 20],
                    "context_length": 8192,
                    "variant": variant,
                    "generation_truncated": False,
                    "continuation_token_ids": [1, 2],
                    "first_token_id": 1,
                    "response": "answer 1234567",
                    "ttft_ms": (40.0 if candidate else 100.0),
                    "phase_timings_ms": (
                        {
                            "source_full_prefix_prefill": 4.0,
                            "source_query_attention_scoring": 2.0,
                            "saliency_selection_and_materialization": 1.0,
                            "selected_target_native_prefill": 5.0,
                            "content_rope_strip": 1.0,
                            "mapping_and_shard_transfer": 3.0,
                            "scatter_exact_kv": 1.0,
                            "release_repair_workspace": 1.0,
                            "target_query_and_first_token": 2.0,
                        }
                        if candidate
                        else {
                            "target_prefix_prefill": 90.0,
                            "target_query_and_first_token": 5.0,
                        }
                    ),
                    "prefix_token_count": 8000 if index % 2 == 0 else 32000,
                    "mapped_prefix_token_count": (
                        (8000 if index % 2 == 0 else 32000) if candidate else 0
                    ),
                    "exact_target_repair_tokens": 512 if candidate else 0,
                    "exact_target_prefill_tokens": 512 if candidate else 0,
                    "candidate_cache_token_count_before_query": (
                        (8000 if index % 2 == 0 else 32000) if candidate else 0
                    ),
                    "cache_mode": "mapped_repair",
                    "prefix_token_sha256": HASH,
                    "query_token_sha256": OTHER_HASH,
                    "selected_position_sha256": (
                        token_ids_sha256(range(512))
                        if candidate
                        else token_ids_sha256(())
                    ),
                    "selected_token_sha256": OTHER_HASH,
                    "selected_token_positions": list(range(512)) if candidate else [],
                    "selected_token_count": 512 if candidate else 0,
                }
            )
            scored.append(
                {
                    "case_id": case_id,
                    "variant": variant,
                    "official_ruler_containment_score": 100.0,
                    "f1": 1.0,
                    "exact_set_match": True,
                }
            )
    return {
        "schema_version": RULER_SCHEMA,
        "complete": True,
        "mapper": {"sha256": HASH, "used": True},
        "repair_config": {"cache_mode": "mapped_repair", "max_new_tokens": 128},
        "case_count": len(case_ids),
        "case_ids": case_ids,
        "rows": rows,
        "report": {"per_example": scored},
    }


def _longbench_artifact() -> dict[str, object]:
    rows: list[dict[str, object]] = []
    case_ids = [f"long-{index:03d}" for index in range(60)]
    for index, case_id in enumerate(case_ids):
        for variant in ("target_native", "saliency_repaired_kv"):
            candidate = variant == "saliency_repaired_kv"
            rows.append(
                {
                    "case_id": case_id,
                    "variant": variant,
                    "category": LONGBENCH_CASE_CATEGORIES[index],
                    "length_bucket": LONGBENCH_LENGTH_BUCKETS[index],
                    "prediction": "A",
                    "expected_answer": "A",
                    "correct": True,
                    "choice_logits": {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0},
                    "ttft_ms": 45.0 if candidate else 100.0,
                    "phase_timings_ms": (
                        {
                            "source_full_document_prefill": 4.0,
                            "source_query_attention_scoring": 2.0,
                            "saliency_selection_and_materialization": 1.0,
                            "selected_target_native_prefill": 5.0,
                            "content_rope_strip": 1.0,
                            "mapping_and_shard_transfer": 3.0,
                            "scatter_exact_kv": 1.0,
                            "release_repair_workspace": 1.0,
                            "target_identical_query_and_choice_logits": 2.0,
                        }
                        if candidate
                        else {
                            "target_full_document_prefill": 90.0,
                            "target_identical_query_and_choice_logits": 5.0,
                        }
                    ),
                    "document_token_count": 4000 if index % 2 == 0 else 16000,
                    "query_token_count": 100,
                    "mapped_document_token_count": (
                        (4000 if index % 2 == 0 else 16000) if candidate else 0
                    ),
                    "exact_target_repair_token_count": 512 if candidate else 0,
                    "candidate_cache_token_count": (
                        (4000 if index % 2 == 0 else 16000) if candidate else 0
                    ),
                    "cache_mode": "mapped_repair",
                    "full_mapped_cache_created": candidate,
                    "document_token_sha256": HASH,
                    "query_token_sha256": OTHER_HASH,
                    "selected_position_sha256": (
                        token_ids_sha256(range(512))
                        if candidate
                        else token_ids_sha256(())
                    ),
                    "selected_token_sha256": OTHER_HASH,
                    "selected_token_positions": list(range(512)) if candidate else [],
                    "post_halo_selected_token_count": 512 if candidate else 0,
                    "mapper_sha256": HASH,
                    "source_logit_weight": 0.0,
                    "source_choice_logits": None,
                    "blended_choice_logprobs": None,
                    "peak_cuda_allocated_bytes": {
                        "0": 1000 if candidate else 1200,
                        "1": 2000 if candidate else 2400,
                    },
                }
            )
    return {
        "schema_version": LONGBENCH_SCHEMA,
        "complete": True,
        "mapper": {"sha256": HASH},
        "repair_config": {
            "cache_mode": "mapped_repair",
            "source_logit_weight": 0.0,
            "category_source_logit_weights": None,
        },
        "full_frozen_case_count": len(case_ids),
        "cases_file": {"path": "frozen.jsonl", "sha256": HASH},
        "case_count": len(case_ids),
        "case_ids": case_ids,
        "rows": rows,
        "report": {"quality_retention": 1.0},
    }


def _controls_artifact(case_ids: list[str]) -> dict[str, object]:
    rows = []
    for case_id in case_ids:
        for variant in (
            "target_native",
            "saliency_repaired_kv",
            "no_context_target",
            "shuffled_repair",
        ):
            rows.append(
                {
                    "case_id": case_id,
                    "variant": variant,
                    "response": (
                        "answer 1234567"
                        if variant in {"target_native", "saliency_repaired_kv"}
                        else "no answer"
                    ),
                    "ttft_ms": 1.0,
                }
            )
    return {
        "schema_version": CONTROLS_SCHEMA,
        "complete": True,
        "control_config": {"cache_mode": "mapped_repair", "margin": 0.0},
        "case_ids": case_ids,
        "cases_sha256": HASH,
        "report": {
            "variants": {
                "target_native": {"f1": 1.0},
                "saliency_repaired_kv": {"f1": 1.0},
                "no_context_target": {"f1": 0.0},
                "shuffled_repair": {"f1": 0.0},
            }
        },
        "rows": rows,
        "controls_passed": True,
    }


def _write_inputs(
    tmp_path: Path,
    *,
    ruler_artifact: dict[str, object] | None = None,
    longbench_artifact: dict[str, object] | None = None,
    controls_artifact: dict[str, object] | None = None,
    longbench_case_mutation=None,
) -> dict[str, object]:
    ruler_payload = ruler_artifact or _ruler_artifact()
    longbench_payload = longbench_artifact or _longbench_artifact()
    ruler = tmp_path / "ruler.json"
    longbench = tmp_path / "longbench.json"
    controls = tmp_path / "controls.json"
    ruler_cases = tmp_path / "ruler-cases.jsonl"
    longbench_cases = tmp_path / "longbench-cases.jsonl"
    calibration_cases = tmp_path / "calibration-cases.jsonl"
    freeze_manifest = tmp_path / "freeze-manifest.json"
    method_lock = tmp_path / "method-lock.json"
    method_amendment = tmp_path / "method-amendment.json"
    ruler_case_ids = list(ruler_payload["case_ids"])
    longbench_case_ids = list(longbench_payload["case_ids"])
    ruler_cases.write_text(
        "".join(
            json.dumps(
                {
                    "id": case_id,
                    "task": RULER_TASKS[index // 20],
                    "context_length": 8192,
                    "expected_answer_atoms": ["1234567"],
                }
            )
            + "\n"
            for index, case_id in enumerate(ruler_case_ids)
        ),
        encoding="utf-8",
    )
    longbench_case_rows = []
    for index, case_id in enumerate(longbench_case_ids):
        prefix = f"prompt-{case_id}"
        probe = "?"
        longbench_case_rows.append(
            {
                "id": case_id,
                "category": LONGBENCH_CASE_CATEGORIES[index],
                "length_bucket": LONGBENCH_LENGTH_BUCKETS[index],
                "expected_answer": "A",
                "prefix": prefix,
                "probe": probe,
                "prompt_sha256": hashlib.sha256((prefix + probe).encode()).hexdigest(),
                "source_token_count": (4000 if index % 2 == 0 else 16000) + 100,
                "target_token_count": (4000 if index % 2 == 0 else 16000) + 100,
            }
        )
    if longbench_case_mutation is not None:
        longbench_case_mutation(longbench_case_rows)
    longbench_cases.write_text(
        "".join(json.dumps(case) + "\n" for case in longbench_case_rows),
        encoding="utf-8",
    )
    calibration_case_rows = [
        {**case, "id": f"cal-{index:03d}"}
        for index, case in enumerate(longbench_case_rows)
    ]
    calibration_cases.write_text(
        "".join(json.dumps(case) + "\n" for case in calibration_case_rows),
        encoding="utf-8",
    )
    ruler_cases_sha = sha256_file(ruler_cases)
    longbench_cases_sha = sha256_file(longbench_cases)
    calibration_cases_sha = sha256_file(calibration_cases)
    longbench_payload["cases_file"] = {
        "path": str(longbench_cases),
        "sha256": longbench_cases_sha,
    }
    controls_payload = controls_artifact or _controls_artifact(ruler_case_ids)
    controls_payload["case_ids"] = ruler_case_ids
    controls_payload["cases_sha256"] = ruler_cases_sha
    controls_payload["control_config"]["cache_mode"] = ruler_payload["repair_config"][
        "cache_mode"
    ]
    freeze_payload = {
        "schema_version": "kv-transfer-longbench-v2-freeze/v2",
        "case_count": 60,
        "ids": longbench_case_ids,
        "cases_sha256": stable_json_sha256(longbench_case_rows),
        "exclusion_case_count": 60,
        "exclusion_cases_sha256": stable_json_sha256(calibration_case_rows),
        "exclusion_ids_sha256": stable_json_sha256(
            [str(case["id"]) for case in calibration_case_rows]
        ),
    }
    ruler.write_text(json.dumps(ruler_payload), encoding="utf-8")
    longbench.write_text(json.dumps(longbench_payload), encoding="utf-8")
    controls.write_text(json.dumps(controls_payload), encoding="utf-8")
    freeze_manifest.write_text(json.dumps(freeze_payload), encoding="utf-8")
    method_lock_payload = {
        "schema_version": "llama-8b-to-70b-holdout-lock/v1",
        "case_count": 60,
        "overlap_with_calibration": 0,
        "excluded_calibration_case_count": 60,
        "cases_file_sha256": longbench_cases_sha,
        "cases_stable_json_sha256": stable_json_sha256(longbench_case_rows),
        "method": dict(longbench_payload["repair_config"]),
    }
    method_lock.write_text(json.dumps(method_lock_payload), encoding="utf-8")
    method_lock_sha = sha256_file(method_lock)
    method_amendment.write_text(
        json.dumps(
            {
                "schema_version": "llama-8b-to-70b-holdout-lock-amendment/v1",
                "original_lock_sha256": method_lock_sha,
                "quality_method_changed": False,
                "benchmark_cases_changed": False,
                "changes": {"target_max_memory": {"0": "1GiB"}},
                "unchanged_method": dict(longbench_payload["repair_config"]),
            }
        ),
        encoding="utf-8",
    )
    return {
        "ruler_path": ruler,
        "longbench_path": longbench,
        "controls_path": controls,
        "ruler_cases_path": ruler_cases,
        "longbench_cases_path": longbench_cases,
        "calibration_cases_path": calibration_cases,
        "freeze_manifest_path": freeze_manifest,
        "method_lock_path": method_lock,
        "method_amendment_paths": [method_amendment],
        "expected_ruler_artifact_sha256": sha256_file(ruler),
        "expected_longbench_artifact_sha256": sha256_file(longbench),
        "expected_controls_artifact_sha256": sha256_file(controls),
        "expected_ruler_cases_sha256": ruler_cases_sha,
        "expected_longbench_cases_sha256": longbench_cases_sha,
        "expected_calibration_cases_sha256": calibration_cases_sha,
        "expected_freeze_manifest_sha256": sha256_file(freeze_manifest),
        "expected_method_lock_sha256": method_lock_sha,
        "expected_method_amendment_sha256s": [sha256_file(method_amendment)],
    }


def _sparse_artifacts() -> tuple[dict[str, object], dict[str, object]]:
    ruler = _ruler_artifact()
    ruler["repair_config"] = {
        **ruler["repair_config"],
        "cache_mode": "sparse_exact",
    }
    ruler["mapper"] = {"sha256": HASH, "used": False}
    for row in ruler["rows"]:
        if row["variant"] == "saliency_repaired_kv":
            row["cache_mode"] = "sparse_exact"
            row["mapped_prefix_token_count"] = 0
            row["candidate_cache_token_count_before_query"] = 512
            row["phase_timings_ms"] = {
                "source_full_prefix_prefill": 4.0,
                "source_query_attention_scoring": 2.0,
                "saliency_selection_and_materialization": 1.0,
                "selected_target_native_prefill": 5.0,
                "target_query_and_first_token": 2.0,
            }

    longbench = _longbench_artifact()
    longbench["repair_config"] = {
        "cache_mode": "sparse_exact",
        "source_logit_weight": 0.0,
        "category_source_logit_weights": None,
    }
    longbench["mapper"] = None
    for row in longbench["rows"]:
        if row["variant"] == "saliency_repaired_kv":
            row["cache_mode"] = "sparse_exact"
            row["mapped_document_token_count"] = 0
            row["candidate_cache_token_count"] = 512
            row["full_mapped_cache_created"] = False
            row["mapper_sha256"] = None
            row["phase_timings_ms"] = {
                "source_full_document_prefill": 4.0,
                "source_query_attention_scoring": 2.0,
                "saliency_selection_and_materialization": 1.0,
                "selected_target_native_prefill": 5.0,
                "target_identical_query_and_choice_logits": 2.0,
            }
    return ruler, longbench


def _build(tmp_path: Path, **overrides) -> dict[str, object]:
    kwargs = {
        **_write_inputs(tmp_path),
        "native_peak_gpu_memory_gib": 140.0,
        "mapped_peak_gpu_memory_gib": 145.0,
        "native_end_to_end_median_ms": 1000.0,
        "mapped_end_to_end_median_ms": 600.0,
        "regression_tests_passed": True,
    }
    kwargs.update(overrides)
    return build_final_manifest(**kwargs)


def test_helmet_adapter_uses_official_greedy_quality_and_binds_runtime_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = {
        "ttft_ms": 100.0,
        "end_to_end_ms": 120.0,
    }
    candidate = {
        "ttft_ms": 40.0,
        "end_to_end_ms": 55.0,
    }
    longbench_kwargs: dict[str, object] = {}
    constrained = {
        "native_score": 0.1,
        "candidate_score": 0.9,
        "peak_cuda_allocated_bytes_by_variant_device": {
            "target_native": {
                "0": {
                    "max_allocated_bytes": 1200,
                    "median_allocated_bytes": 1200.0,
                    "sample_count": 229,
                }
            },
            "saliency_repaired_kv": {
                "0": {
                    "max_allocated_bytes": 900,
                    "median_allocated_bytes": 900.0,
                    "sample_count": 229,
                }
            },
        },
    }
    report = {
        "schema_version": "kv-transfer-helmet-longqa-report/v1",
        "benchmark": "HELMET LongQA infbench_choice_eng_65326",
        "case_count": 229,
        "bootstrap": {"seed": 42, "samples": 10_000},
        "official_10_token_greedy_audit": {
            "native": {"correct": 183, "accuracy": 183 / 229},
            "candidate": {"correct": 179, "accuracy": 179 / 229},
            "quality_retention_paired_bootstrap_95_ci": [0.95, 1.01],
        },
        "predeclared_dev_selected_logit_bridge": {"selected": True},
    }
    monkeypatch.setattr(manifest_module, "validate_helmet_cases", lambda _cases: None)
    monkeypatch.setattr(
        manifest_module, "_paired_rows", lambda *_args, **_kwargs: [(native, candidate)]
    )
    def fake_longbench_evidence(*_args, **kwargs):
        longbench_kwargs.update(kwargs)
        return constrained, [], {}, {}

    monkeypatch.setattr(
        manifest_module, "_longbench_evidence", fake_longbench_evidence
    )
    monkeypatch.setattr(
        manifest_module,
        "score_target_artifact",
        lambda *_args, **_kwargs: report,
    )

    benchmark, ttft, memory, e2e = manifest_module._helmet_evidence(
        {}, report, cases=[{"id": "case"}], cases_sha256=HASH
    )

    assert benchmark["native_score"] == 183 / 229
    assert benchmark["candidate_score"] == 179 / 229
    assert benchmark["native_correct"] == 183
    assert benchmark["candidate_correct"] == 179
    assert benchmark["quality_retention"] == pytest.approx(179 / 183)
    assert benchmark["metric_protocol"]["primary"].startswith("official_10_token")
    assert benchmark["auxiliary_constrained_choice"]["candidate_score"] == 0.9
    assert ttft == {65536: [0.4]}
    assert set(memory) == {"target_native", "mapped_cache"}
    assert e2e == {"native_median_ms": 120.0, "mapped_median_ms": 55.0}
    assert longbench_kwargs == {"expected_case_count": 229}


def test_v2_builder_emits_acceptance_compatible_bound_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = {
        name: tmp_path / f"{name}.json"
        for name in (
            "ruler",
            "helmet_target",
            "helmet_report",
            "controls",
            "ruler_cases",
            "helmet_cases",
            "freeze",
            "lock",
            "amendment",
        )
    }
    for path in paths.values():
        path.write_text("{}", encoding="utf-8")
    digest = {name: sha256_file(path) for name, path in paths.items()}
    ruler_benchmark = {
        "native_score": 1.0,
        "candidate_score": 1.0,
        "sample_count": 80,
        "quality_retention": 1.0,
        "paired_ci_95": [1.0, 1.0],
        "critical_slices": [
            {
                "name": f"task:{task}",
                "quality_retention": 1.0,
                "sample_count": 20,
            }
            for task in RULER_TASKS
        ]
        + [
            {
                "name": "context_length:8192",
                "quality_retention": 1.0,
                "sample_count": 80,
            }
        ],
        "expected_slice_counts": {
            **{f"task:{task}": 20 for task in RULER_TASKS},
            "context_length:8192": 80,
        },
        "candidate_cache_mode": "sparse_exact",
        "mapper_sha256": None,
    }
    helmet_benchmark = {
        "native_score": 183 / 229,
        "candidate_score": 183 / 229,
        "native_correct": 183,
        "candidate_correct": 183,
        "sample_count": 229,
        "quality_retention": 1.0,
        "paired_ci_95": [1.0, 1.0],
        "critical_slices": [
            {"name": name, "quality_retention": 1.0, "sample_count": 229}
            for name in ("context_length:65536", "split:longbook_choice_eng")
        ],
        "expected_slice_counts": {
            "context_length:65536": 229,
            "split:longbook_choice_eng": 229,
        },
        "metric_protocol": {
            "primary": "official_10_token_greedy_generation_with_pinned_helmet_parser",
            "metric": "exact_match",
            "maximum_new_tokens": 10,
            "bootstrap": {
                "method": "paired_percentile_relative_retention",
                "seed": 43,
                "resamples": 10_000,
            },
            "auxiliary": "constrained_abcd_first_token_logits",
        },
        "provenance": {
            "benchmark": "HELMET",
            "task": "infbench_choice_eng_65326",
            "source_dataset": "xinrongzhang2022/InfiniteBench",
            "source_split": "longbook_choice_eng",
            "helmet_revision": "aeadacc6593e9a222a84b0660b186a4e23d2efda",
            "source_dataset_revision": "90f0394333616266d9fe85824ceaf505093cbaa5",
            "context_length": 65536,
            "sample_count": 229,
            "metric": "exact_match",
            "shots": 2,
            "max_new_tokens": 10,
        },
    }
    memory = {
        variant: {
            "0": {
                "max_allocated_bytes": 1000,
                "median_allocated_bytes": 900.0,
                "sample_count": 229,
            }
        }
        for variant in ("target_native", "mapped_cache")
    }
    monkeypatch.setattr(
        manifest_module,
        "_frozen_cases",
        lambda _path, *, expected_sha256, expected_count, label: (
            [{"id": f"{label}-{index}"} for index in range(expected_count)],
            expected_sha256,
        ),
    )
    artifacts = {
        "ruler": {"repair_config": {"cache_mode": "sparse_exact"}},
        "HELMET target": {
            "repair_config": {"cache_mode": "sparse_exact"},
            "cases_file": {"sha256": digest["helmet_cases"]},
        },
    }
    monkeypatch.setattr(
        manifest_module,
        "_load_artifact",
        lambda _path, label: artifacts.get(label, {}),
    )
    monkeypatch.setattr(
        manifest_module, "_validate_helmet_freeze", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        manifest_module, "_validate_helmet_method_lock", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(manifest_module, "_paired_rows", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        manifest_module,
        "_ruler_evidence",
        lambda *_args, **_kwargs: (ruler_benchmark, [], {8192: [0.4] * 80}),
    )
    monkeypatch.setattr(
        manifest_module,
        "_helmet_evidence",
        lambda *_args, **_kwargs: (
            helmet_benchmark,
            {65536: [0.4] * 229},
            memory,
            {"native_median_ms": 100.0, "mapped_median_ms": 50.0},
        ),
    )
    monkeypatch.setattr(
        manifest_module, "_validate_controls_artifact", lambda *_args, **_kwargs: 0.0
    )

    manifest = build_final_manifest_v2(
        ruler_path=paths["ruler"],
        helmet_target_path=paths["helmet_target"],
        helmet_report_path=paths["helmet_report"],
        controls_path=paths["controls"],
        ruler_cases_path=paths["ruler_cases"],
        helmet_cases_path=paths["helmet_cases"],
        helmet_freeze_manifest_path=paths["freeze"],
        method_lock_path=paths["lock"],
        method_amendment_paths=[],
        expected_ruler_artifact_sha256=digest["ruler"],
        expected_helmet_target_artifact_sha256=digest["helmet_target"],
        expected_helmet_report_sha256=digest["helmet_report"],
        expected_controls_artifact_sha256=digest["controls"],
        expected_ruler_cases_sha256=digest["ruler_cases"],
        expected_helmet_cases_sha256=digest["helmet_cases"],
        expected_helmet_freeze_manifest_sha256=digest["freeze"],
        expected_method_lock_sha256=digest["lock"],
        expected_method_amendment_sha256s=[],
        native_peak_gpu_memory_gib=140.0,
        mapped_peak_gpu_memory_gib=100.0,
        regression_tests_passed=True,
    )

    assert manifest["schema_version"] == MANIFEST_SCHEMA_V2
    assert manifest["declared_context_lengths"] == [8192, 65536]
    helmet_source = manifest["source_artifacts"]["helmet_longqa"]
    assert helmet_source["report_sha256"] == digest["helmet_report"]
    acceptance = build_acceptance_report(manifest)
    failed = [check for check in acceptance["checks"] if not check["passed"]]
    assert acceptance["outcome"] == "pass", failed


def _with_multiple_exclusions(
    inputs: dict[str, object], tmp_path: Path
) -> dict[str, object]:
    calibration_path = inputs["calibration_cases_path"]
    holdout_path = inputs["longbench_cases_path"]
    freeze_path = inputs["freeze_manifest_path"]
    assert isinstance(calibration_path, Path)
    assert isinstance(holdout_path, Path)
    assert isinstance(freeze_path, Path)
    calibration = [
        json.loads(line) for line in calibration_path.read_text().splitlines()
    ]
    holdout = [json.loads(line) for line in holdout_path.read_text().splitlines()]
    development = [
        {**case, "id": f"dev-{index:03d}"} for index, case in enumerate(holdout)
    ]
    development_path = tmp_path / "development-cases.jsonl"
    development_path.write_text(
        "".join(json.dumps(case) + "\n" for case in development), encoding="utf-8"
    )
    ordered = [calibration, development]
    ordered_cases = [case for cases in ordered for case in cases]
    ordered_ids = [str(case["id"]) for case in ordered_cases]
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze.update(
        {
            "exclusion_case_count": 120,
            "exclusion_cases_sha256": stable_json_sha256(ordered_cases),
            "exclusion_ids_sha256": stable_json_sha256(ordered_ids),
            "exclusion_unique_case_count": 120,
            "exclusion_unique_ids_sha256": stable_json_sha256(sorted(ordered_ids)),
            "exclusion_files": [
                {
                    "path": f"ignored-{index}.jsonl",
                    "case_count": len(cases),
                    "raw_sha256": sha256_file(path),
                    "stable_sha256": stable_json_sha256(cases),
                    "ids_sha256": stable_json_sha256(
                        [str(case["id"]) for case in cases]
                    ),
                }
                for index, (path, cases) in enumerate(
                    ((calibration_path, calibration), (development_path, development))
                )
            ],
        }
    )
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    inputs.update(
        {
            "development_cases_path": development_path,
            "expected_development_cases_sha256": sha256_file(development_path),
            "expected_freeze_manifest_sha256": sha256_file(freeze_path),
        }
    )
    return inputs


def _cli_input_args(inputs: dict[str, object]) -> list[str]:
    pairs = [
        ("--ruler", "ruler_path"),
        ("--longbench", "longbench_path"),
        ("--controls", "controls_path"),
        ("--ruler-cases", "ruler_cases_path"),
        ("--longbench-cases", "longbench_cases_path"),
        ("--calibration-cases", "calibration_cases_path"),
        ("--freeze-manifest", "freeze_manifest_path"),
        ("--method-lock", "method_lock_path"),
        ("--method-amendment", "method_amendment_paths"),
        ("--expected-ruler-artifact-sha256", "expected_ruler_artifact_sha256"),
        (
            "--expected-longbench-artifact-sha256",
            "expected_longbench_artifact_sha256",
        ),
        ("--expected-controls-artifact-sha256", "expected_controls_artifact_sha256"),
        ("--expected-ruler-cases-sha256", "expected_ruler_cases_sha256"),
        ("--expected-longbench-cases-sha256", "expected_longbench_cases_sha256"),
        ("--expected-calibration-cases-sha256", "expected_calibration_cases_sha256"),
        ("--expected-freeze-manifest-sha256", "expected_freeze_manifest_sha256"),
        ("--expected-method-lock-sha256", "expected_method_lock_sha256"),
        (
            "--expected-method-amendment-sha256",
            "expected_method_amendment_sha256s",
        ),
    ]
    if "development_cases_path" in inputs:
        pairs.extend(
            [
                ("--development-cases", "development_cases_path"),
                (
                    "--expected-development-cases-sha256",
                    "expected_development_cases_sha256",
                ),
            ]
        )
    args: list[str] = []
    for flag, key in pairs:
        value = inputs[key]
        if isinstance(value, list):
            for item in value:
                args.extend((flag, str(item)))
        else:
            args.extend((flag, str(value)))
    return args


def test_manifest_matches_acceptance_schema_and_passes_evaluator(
    tmp_path: Path,
) -> None:
    manifest = _build(tmp_path)

    verdict = build_acceptance_report(manifest)

    assert verdict["passed"] is True
    assert manifest["mapped_no_native_prefill"] is True
    assert manifest["candidate_cache_mode"] == "mapped_repair"
    assert manifest["declared_context_lengths"] == [4100, 8192, 16100]
    latency = manifest["latency"]
    assert isinstance(latency, dict)
    assert [
        row["paired_median_ttft_ratio"] for row in latency["by_context_length"]
    ] == [
        0.45,
        0.4,
        0.45,
    ]
    assert manifest["bootstrap"]["seed"] == BOOTSTRAP_SEED
    assert len(manifest["source_artifacts"]["ruler"]["sha256"]) == 64
    memory = manifest["memory"]["longbench_peak_cuda_allocated_bytes_by_variant_device"]
    assert memory["target_native"]["0"] == {
        "max_allocated_bytes": 1200,
        "median_allocated_bytes": 1200.0,
        "sample_count": 60,
    }
    assert memory["saliency_repaired_kv"]["1"]["max_allocated_bytes"] == 2000


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda artifact: artifact["rows"][1].pop("peak_cuda_allocated_bytes"),
            "peak_cuda_allocated_bytes must be an object",
        ),
        (
            lambda artifact: artifact["rows"][0].update(
                peak_cuda_allocated_bytes={"0": -1}
            ),
            "non-negative integer",
        ),
    ],
)
def test_longbench_cuda_peak_memory_is_required_and_nonnegative(
    tmp_path: Path, mutation, match: str
) -> None:
    longbench = _longbench_artifact()
    mutation(longbench)
    kwargs = _write_inputs(tmp_path, longbench_artifact=longbench)
    with pytest.raises(ValueError, match=match):
        build_final_manifest(**kwargs)


def test_source_logit_bridge_requires_config_consistency_and_finite_choice_maps(
    tmp_path: Path,
) -> None:
    longbench = _longbench_artifact()
    longbench["repair_config"]["source_logit_weight"] = 0.1
    longbench["repair_config"]["category_source_logit_weights"] = {
        "Code Repository Understanding": 0.25
    }
    scores = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    for row in longbench["rows"]:
        if row["variant"] == "saliency_repaired_kv":
            row["source_logit_weight"] = (
                0.25 if row["category"] == "Code Repository Understanding" else 0.1
            )
            row["source_choice_logits"] = scores
            maximum = max(scores.values())
            normalizer = maximum + math.log(
                sum(math.exp(value - maximum) for value in scores.values())
            )
            row["blended_choice_logprobs"] = {
                choice: value - normalizer for choice, value in scores.items()
            }

    manifest = build_final_manifest(
        **_write_inputs(tmp_path, longbench_artifact=longbench)
    )
    bridge = manifest["benchmarks"]["real_workload"]["source_logit_bridge"]
    assert bridge["global_weight"] == 0.1
    assert bridge["category_weights"] == {"Code Repository Understanding": 0.25}
    assert bridge["positive_weight_candidate_count"] == 60

    longbench["rows"][1]["source_logit_weight"] = 0.2
    with pytest.raises(ValueError, match="effective source logit weight differs"):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))

    longbench["rows"][1]["source_logit_weight"] = 0.1
    longbench["rows"][1]["source_choice_logits"] = None
    with pytest.raises(ValueError, match="required when source logit weight"):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))


@pytest.mark.parametrize(
    ("field", "match"),
    [
        ("expected_ruler_artifact_sha256", "RULER artifact SHA-256 differs"),
        ("expected_longbench_artifact_sha256", "LongBench artifact SHA-256 differs"),
        ("expected_controls_artifact_sha256", "controls artifact SHA-256 differs"),
        ("expected_ruler_cases_sha256", "RULER frozen cases SHA-256 differs"),
        (
            "expected_longbench_cases_sha256",
            "LongBench frozen cases SHA-256 differs",
        ),
    ],
)
def test_all_artifact_and_frozen_case_identities_are_pinned(
    tmp_path: Path, field: str, match: str
) -> None:
    kwargs = _write_inputs(tmp_path)
    kwargs[field] = OTHER_HASH

    with pytest.raises(ValueError, match=match):
        build_final_manifest(**kwargs)


def test_controls_are_recomputed_and_must_match_ruler_cases(tmp_path: Path) -> None:
    controls = _controls_artifact([f"ruler-{index:03d}" for index in range(80)])
    for row in controls["rows"]:
        if row["variant"] == "saliency_repaired_kv":
            row["response"] = "no answer"

    with pytest.raises(ValueError, match="does not pass when recomputed"):
        build_final_manifest(**_write_inputs(tmp_path, controls_artifact=controls))


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda row: row.update(prediction="B"),
            "prediction differs from recomputed logits",
        ),
        (
            lambda row: row.update(correct=False),
            "correct differs from recomputed prediction",
        ),
        (
            lambda row: row.update(
                blended_choice_logprobs={"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
            ),
            "blended_choice_logprobs differ from raw logits",
        ),
    ],
)
def test_candidate_quality_is_recomputed_from_raw_logits(
    tmp_path: Path, mutation, match: str
) -> None:
    longbench = _longbench_artifact()
    mutation(longbench["rows"][1])

    with pytest.raises(ValueError, match=match):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))


def test_missing_explicit_operational_evidence_remains_fail_closed(
    tmp_path: Path,
) -> None:
    manifest = build_final_manifest(**_write_inputs(tmp_path))
    verdict = build_acceptance_report(manifest)

    assert manifest["validity"]["controls_passed"] is True
    assert manifest["memory"]["native_peak_gpu_memory_gib"] is None
    assert verdict["outcome"] == "invalid_experiment"


def test_sparse_exact_artifacts_pass_without_longbench_mapper(tmp_path: Path) -> None:
    ruler, longbench = _sparse_artifacts()
    manifest = build_final_manifest(
        **_write_inputs(tmp_path, ruler_artifact=ruler, longbench_artifact=longbench),
        native_peak_gpu_memory_gib=140.0,
        mapped_peak_gpu_memory_gib=100.0,
        native_end_to_end_median_ms=1000.0,
        mapped_end_to_end_median_ms=500.0,
        regression_tests_passed=True,
    )

    assert manifest["candidate_cache_mode"] == "sparse_exact"
    assert manifest["mapped_no_native_prefill"] is True
    assert manifest["benchmarks"]["real_workload"]["mapper_sha256"] is None
    assert build_acceptance_report(manifest)["passed"] is True


def test_sparse_exact_still_rejects_full_cache_and_full_prefill_phase(
    tmp_path: Path,
) -> None:
    ruler, longbench = _sparse_artifacts()
    longbench["rows"][1]["candidate_cache_token_count"] = 4000
    with pytest.raises(
        ValueError, match="sparse exact cache must be positive and partial"
    ):
        build_final_manifest(
            **_write_inputs(
                tmp_path, ruler_artifact=ruler, longbench_artifact=longbench
            )
        )

    longbench["rows"][1]["candidate_cache_token_count"] = 512
    longbench["rows"][1]["phase_timings_ms"] = {"target_full_document_prefill": 1.0}
    with pytest.raises(ValueError, match="forbidden native full prefill"):
        build_final_manifest(
            **_write_inputs(
                tmp_path, ruler_artifact=ruler, longbench_artifact=longbench
            )
        )


def test_sparse_optional_mapper_hash_is_validated_when_present(tmp_path: Path) -> None:
    ruler, longbench = _sparse_artifacts()
    longbench["rows"][1]["mapper_sha256"] = "invalid"
    with pytest.raises(ValueError, match="SHA-256"):
        build_final_manifest(
            **_write_inputs(
                tmp_path, ruler_artifact=ruler, longbench_artifact=longbench
            )
        )


def test_bootstrap_retention_is_deterministic() -> None:
    first = paired_bootstrap_retention_interval([1, 1, 0], [1, 1, 1])
    second = paired_bootstrap_retention_interval([1, 1, 0], [1, 1, 1])

    assert first == second
    assert first == [0.0, 1.0]


def test_zero_native_score_does_not_penalize_candidate_improvement() -> None:
    assert _retention(0.0, 0.0) == 1.0
    assert _retention(1.0, 0.0) == 1.0


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda artifact: artifact.update(complete=False), "not complete"),
        (
            lambda artifact: artifact["rows"].pop(),
            "paired rows are incomplete",
        ),
        (
            lambda artifact: artifact["rows"][1].update(
                prefix_token_sha256="not-a-hash"
            ),
            "SHA-256",
        ),
        (
            lambda artifact: artifact["rows"][1].update(generation_truncated=True),
            "cap flag is inconsistent",
        ),
        (
            lambda artifact: artifact["rows"][1].update(first_token_id=99),
            "first token differs",
        ),
        (
            lambda artifact: artifact["repair_config"].update(max_new_tokens=0),
            "must be positive",
        ),
        (
            lambda artifact: artifact["rows"][1]["phase_timings_ms"].update(
                target_full_prefix_prefill=1.0
            ),
            "forbidden native full prefill",
        ),
        (
            lambda artifact: artifact["rows"][1].update(
                exact_target_repair_tokens=8000,
                exact_target_prefill_tokens=8000,
            ),
            "exact target prefill must be less than the full prompt",
        ),
    ],
)
def test_ruler_validity_failures_are_rejected(
    tmp_path: Path, mutation, match: str
) -> None:
    ruler = _ruler_artifact()
    mutation(ruler)
    with pytest.raises(ValueError, match=match):
        build_final_manifest(**_write_inputs(tmp_path, ruler_artifact=ruler))


def test_ruler_uniformly_capped_generation_is_scored_and_reported(
    tmp_path: Path,
) -> None:
    ruler = _ruler_artifact()
    candidate = ruler["rows"][1]
    candidate["continuation_token_ids"] = list(range(128))
    candidate["first_token_id"] = 0
    candidate["generation_truncated"] = True

    manifest = build_final_manifest(
        **_write_inputs(tmp_path, ruler_artifact=ruler),
        native_peak_gpu_memory_gib=140.0,
        mapped_peak_gpu_memory_gib=145.0,
        native_end_to_end_median_ms=1000.0,
        mapped_end_to_end_median_ms=600.0,
        regression_tests_passed=True,
    )

    cap = manifest["benchmarks"]["ruler"]["generation_cap"]
    assert cap == {
        "max_new_tokens": 128,
        "truncated_count_by_variant": {
            "target_native": 0,
            "saliency_repaired_kv": 1,
        },
    }
    assert manifest["benchmarks"]["ruler"]["sample_count"] == 80


def test_longbench_requires_full_sample_mapping_and_matching_mapper(
    tmp_path: Path,
) -> None:
    longbench = _longbench_artifact()
    longbench["full_frozen_case_count"] = 59
    longbench["rows"][1]["mapped_document_token_count"] = 0
    with pytest.raises(ValueError, match="exactly 60 frozen cases"):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))

    longbench["full_frozen_case_count"] = 60
    longbench["rows"][1]["mapper_sha256"] = OTHER_HASH
    with pytest.raises(ValueError, match="mapper hash differs"):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda artifact: artifact["rows"][1].update(mapped_document_token_count=0),
            "mapped repair must map document tokens",
        ),
        (
            lambda artifact: artifact["rows"][1].update(
                exact_target_repair_token_count=4000
            ),
            "exact target prefill must be less than the full prompt",
        ),
        (
            lambda artifact: artifact["rows"][1]["phase_timings_ms"].update(
                target_full_document_prefill=1.0
            ),
            "forbidden native full prefill",
        ),
    ],
)
def test_longbench_mapping_and_phase_failures_are_rejected(
    tmp_path: Path, mutation, match: str
) -> None:
    longbench = _longbench_artifact()
    mutation(longbench)
    with pytest.raises(ValueError, match=match):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda cases: cases[0].update(prompt_sha256=OTHER_HASH),
            "prompt hash differs",
        ),
        (
            lambda cases: cases[0].update(target_token_count=999),
            "token counts differ from frozen case",
        ),
    ],
)
def test_frozen_longbench_prompt_and_token_metadata_cannot_be_forged(
    tmp_path: Path, mutation, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_final_manifest(
            **_write_inputs(tmp_path, longbench_case_mutation=mutation)
        )


def test_longbench_row_slice_metadata_must_match_frozen_case(tmp_path: Path) -> None:
    longbench = _longbench_artifact()
    for row in longbench["rows"][:2]:
        row["category"] = "Multi-Document QA"

    with pytest.raises(ValueError, match="paired expected answers differ"):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))


def test_ruler_quality_is_recomputed_from_raw_responses(tmp_path: Path) -> None:
    ruler = _ruler_artifact()
    ruler["rows"][0]["response"] = "no numeric answer"

    with pytest.raises(ValueError, match="containment differs from raw response"):
        build_final_manifest(**_write_inputs(tmp_path, ruler_artifact=ruler))


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda row: row.update(ttft_ms=1.0),
            "ttft_ms must cover all pre-first-token phases",
        ),
        (
            lambda row: row["phase_timings_ms"].pop("scatter_exact_kv"),
            "phase set is not an expected pre-first-token path",
        ),
        (
            lambda row: row.update(selected_token_positions=list(reversed(range(512)))),
            "selected positions must be ordered",
        ),
        (
            lambda row: row.update(selected_position_sha256=OTHER_HASH),
            "selected position hash differs",
        ),
    ],
)
def test_timing_and_sparse_selection_evidence_is_reconstructable(
    tmp_path: Path, mutation, match: str
) -> None:
    longbench = _longbench_artifact()
    mutation(longbench["rows"][1])

    with pytest.raises(ValueError, match=match):
        build_final_manifest(**_write_inputs(tmp_path, longbench_artifact=longbench))


def test_calibration_holdout_overlap_is_rejected(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path)
    calibration = inputs["calibration_cases_path"]
    longbench = inputs["longbench_cases_path"]
    assert isinstance(calibration, Path) and isinstance(longbench, Path)
    calibration.write_bytes(longbench.read_bytes())
    inputs["expected_calibration_cases_sha256"] = sha256_file(calibration)

    with pytest.raises(ValueError, match="must be disjoint"):
        build_final_manifest(**inputs)


def test_method_lock_configuration_is_cryptographically_bound(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path)
    lock_path = inputs["method_lock_path"]
    amendment_paths = inputs["method_amendment_paths"]
    assert isinstance(lock_path, Path) and isinstance(amendment_paths, list)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock["method"]["cache_mode"] = "sparse_exact"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    lock_sha = sha256_file(lock_path)
    inputs["expected_method_lock_sha256"] = lock_sha
    amendment_path = amendment_paths[0]
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    amendment["original_lock_sha256"] = lock_sha
    amendment_path.write_text(json.dumps(amendment), encoding="utf-8")
    inputs["expected_method_amendment_sha256s"] = [sha256_file(amendment_path)]

    with pytest.raises(ValueError, match="repair config differs from method lock"):
        build_final_manifest(**inputs)


def test_multiple_exclusion_freeze_binds_both_pinned_files(tmp_path: Path) -> None:
    inputs = _with_multiple_exclusions(_write_inputs(tmp_path), tmp_path)

    manifest = build_final_manifest(**inputs)

    assert (
        manifest["frozen_cases"]["development"]["sha256"]
        == inputs["expected_development_cases_sha256"]
    )


def test_cli_accepts_pinned_multiple_exclusion_files(tmp_path: Path, capsys) -> None:
    inputs = _with_multiple_exclusions(_write_inputs(tmp_path), tmp_path)
    output = tmp_path / "multi-exclusion-manifest.json"

    exit_code = main([*_cli_input_args(inputs), "--output", str(output)])

    assert exit_code == 0, capsys.readouterr().out
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert (
        manifest["frozen_cases"]["development"]["sha256"]
        == inputs["expected_development_cases_sha256"]
    )


def test_multiple_exclusion_freeze_requires_pinned_development_file(
    tmp_path: Path,
) -> None:
    inputs = _with_multiple_exclusions(_write_inputs(tmp_path), tmp_path)
    inputs.pop("development_cases_path")
    inputs.pop("expected_development_cases_sha256")

    with pytest.raises(ValueError, match="requires pinned development cases"):
        build_final_manifest(**inputs)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("case_count", 59, "does not bind pinned calibration cases"),
        ("stable_sha256", OTHER_HASH, "does not bind pinned calibration cases"),
        ("ids_sha256", OTHER_HASH, "does not bind pinned calibration cases"),
        ("raw_sha256", OTHER_HASH, "unpinned exclusion file"),
    ],
)
def test_multiple_exclusion_freeze_rejects_tampered_per_file_bindings(
    tmp_path: Path, field: str, value: object, match: str
) -> None:
    inputs = _with_multiple_exclusions(_write_inputs(tmp_path), tmp_path)
    freeze_path = inputs["freeze_manifest_path"]
    assert isinstance(freeze_path, Path)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze["exclusion_files"][0][field] = value
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    inputs["expected_freeze_manifest_sha256"] = sha256_file(freeze_path)

    with pytest.raises(ValueError, match=match):
        build_final_manifest(**inputs)


@pytest.mark.parametrize(
    "field",
    [
        "exclusion_case_count",
        "exclusion_cases_sha256",
        "exclusion_ids_sha256",
        "exclusion_unique_case_count",
        "exclusion_unique_ids_sha256",
    ],
)
def test_multiple_exclusion_freeze_rejects_tampered_union_binding(
    tmp_path: Path, field: str
) -> None:
    inputs = _with_multiple_exclusions(_write_inputs(tmp_path), tmp_path)
    freeze_path = inputs["freeze_manifest_path"]
    assert isinstance(freeze_path, Path)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze[field] = OTHER_HASH
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    inputs["expected_freeze_manifest_sha256"] = sha256_file(freeze_path)

    with pytest.raises(ValueError, match="does not bind the exclusion union"):
        build_final_manifest(**inputs)


def test_multiple_exclusion_freeze_rejects_holdout_overlap_with_development(
    tmp_path: Path,
) -> None:
    inputs = _with_multiple_exclusions(_write_inputs(tmp_path), tmp_path)
    development_path = inputs["development_cases_path"]
    holdout_path = inputs["longbench_cases_path"]
    assert isinstance(development_path, Path) and isinstance(holdout_path, Path)
    development_path.write_bytes(holdout_path.read_bytes())
    inputs["expected_development_cases_sha256"] = sha256_file(development_path)

    with pytest.raises(ValueError, match="development and holdout.*disjoint"):
        build_final_manifest(**inputs)


def test_method_lock_binds_adaptive_query_chunk_policy_exactly(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path)
    lock_path = inputs["method_lock_path"]
    longbench_path = inputs["longbench_path"]
    amendment_paths = inputs["method_amendment_paths"]
    assert isinstance(lock_path, Path) and isinstance(longbench_path, Path)
    assert isinstance(amendment_paths, list)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    longbench = json.loads(longbench_path.read_text(encoding="utf-8"))
    lock["method"].update(
        {"query_chunk_policy": "adaptive", "query_chunk_ceiling": 8192}
    )
    longbench["repair_config"].update(
        {"query_chunk_policy": "adaptive", "query_chunk_ceiling": 4096}
    )
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    longbench_path.write_text(json.dumps(longbench), encoding="utf-8")
    lock_sha = sha256_file(lock_path)
    inputs["expected_method_lock_sha256"] = lock_sha
    inputs["expected_longbench_artifact_sha256"] = sha256_file(longbench_path)
    amendment_path = amendment_paths[0]
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    amendment["original_lock_sha256"] = lock_sha
    amendment_path.write_text(json.dumps(amendment), encoding="utf-8")
    inputs["expected_method_amendment_sha256s"] = [sha256_file(amendment_path)]

    with pytest.raises(ValueError, match="query_chunk_ceiling"):
        build_final_manifest(**inputs)


def test_cli_writes_manifest_with_explicit_operational_evidence(
    tmp_path: Path, capsys
) -> None:
    inputs = _write_inputs(tmp_path)
    output = tmp_path / "manifest.json"

    exit_code = main(
        [
            *_cli_input_args(inputs),
            "--output",
            str(output),
            "--native-peak-gpu-memory-gib",
            "140",
            "--mapped-peak-gpu-memory-gib",
            "145",
            "--native-end-to-end-median-ms",
            "1000",
            "--mapped-end-to-end-median-ms",
            "600",
            "--regression-tests-passed",
        ]
    )

    printed = json.loads(capsys.readouterr().out)
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert printed["built"] is True
    assert build_acceptance_report(manifest)["passed"] is True


def test_cli_returns_nonzero_for_invalid_artifact(tmp_path: Path, capsys) -> None:
    payload = copy.deepcopy(_ruler_artifact())
    payload["complete"] = False
    inputs = _write_inputs(tmp_path, ruler_artifact=payload)

    exit_code = main(
        [
            *_cli_input_args(inputs),
            "--output",
            str(tmp_path / "manifest.json"),
        ]
    )

    printed = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert printed["built"] is False
