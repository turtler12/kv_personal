from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("hybrid_score", HERE / "hybrid_score.py")
assert SPEC is not None and SPEC.loader is not None
hybrid_score = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hybrid_score)
DIAGNOSTIC = HERE.parent / "counterfactual-logit-diagnostic"


def _hash(character: str) -> str:
    return character * 64


def _selection() -> dict[str, Any]:
    return {
        "cases": [
            {"id": f"{category}-{index:02d}", "category": category}
            for category in hybrid_score.CATEGORIES
            for index in range(8)
        ]
    }


def _teacher(mean: float, content: int, instance: str) -> dict[str, Any]:
    return {
        "instance_id": instance,
        "content_ids": [content],
        "ids": [content, 32007],
        "content_count": 1,
        "total_count": 2,
        "token_logps": [mean, mean],
        "sum_logp": 2 * mean,
        "mean_logp": mean,
        "ids_sha256": hybrid_score._sha([content, 32007]),
    }


def _trace(
    instance: str, inputs: list[list[int]], *, source_only: bool = False
) -> dict[str, Any]:
    calls = []
    cache_length = 3
    for index, ids in enumerate(inputs):
        calls.append({
            "call_index": index,
            "input_ids": ids,
            "input_sha256": hybrid_score._sha(ids),
            "cache_present_before": True,
            "cache_present_after": True,
            "prefix_tokens_forwarded": 0,
            "source_only": source_only,
            "cache_length_before": cache_length,
            "cache_length_after": cache_length + len(ids),
        })
        cache_length += len(ids)
    return {
        "trace_id": f"trace-{instance}",
        "source_only": source_only,
        "cache_present": True,
        "prefix_tokens_forwarded": 0,
        "used_native_prefix": False,
        "generated_native_prefix": False,
        "initial_cache_length": 3,
        "forward_calls": calls,
    }


def _row_artifact_hash(case_id: str, variant: str, arm: str) -> tuple[str, str]:
    return (
        hybrid_score._sha(["artifact", case_id, variant, arm]),
        hybrid_score._sha(["prefix", case_id, variant, arm]),
    )


def _row(case_id: str, category: str, arm: str, variant: str, d: float, serial: int) -> dict[str, Any]:
    artifact_hash, prefix = _row_artifact_hash(case_id, variant, arm)
    artifact = {
        "artifact_id": f"artifact-{serial}",
        "artifact_sha256": artifact_hash,
        "prefix_sha256": prefix,
    }
    scores = {
        "original": _teacher(-1 + d / 2, 10, f"score-o-{serial}"),
        "counterfactual": _teacher(-1 - d / 2, 11, f"score-c-{serial}"),
    }
    expected = 10 if variant == "original" else 11
    executions = {}
    role_inputs = {
        "teacher-original": [[1, 10]],
        "teacher-counterfactual": [[1, 11]],
        "generation": [[1], [expected]],
    }
    source_only = arm in {"mapped", "source_zero"}
    for role in ("teacher-original", "teacher-counterfactual", "generation"):
        trace = _trace(
            f"{role}-{serial}", role_inputs[role], source_only=source_only
        )
        evidence = {
            "artifact_id_before": artifact["artifact_id"],
            "artifact_id_after": artifact["artifact_id"],
            "artifact_sha256_before": artifact["artifact_sha256"],
            "artifact_sha256_after": artifact["artifact_sha256"],
            "prefix_sha256_before": artifact["prefix_sha256"],
            "prefix_sha256_after": artifact["prefix_sha256"],
            "observed_prefix_sha256_before": artifact["prefix_sha256"],
            "observed_prefix_sha256_after": artifact["prefix_sha256"],
            "prefix_length": 3,
            "sequence_length_before": 3,
            "sequence_length_after": trace["forward_calls"][-1]["cache_length_after"],
            "fresh_cache_id": f"fresh-{role}-{serial}",
        }
        executions[role] = {
            "instance_id": f"execution-{role}-{serial}",
            "fresh_cache_id": f"fresh-{role}-{serial}",
            "trace": trace,
            "cache_evidence": evidence,
        }
    base = {
        "schema": hybrid_score.FROZEN_ROW_SCHEMA,
        "inventory": "primary",
        "case_id": case_id,
        "category": category,
        "variant": variant,
        "arm": arm,
        "suffix": {"ids": [1]},
        "geometry": {"target": {
            "prefix_token_count": 3,
            "prefix_ids": [7, 8, 9],
            "geometry_sha256": _hash("a"),
        }},
        "teacher_scores": scores,
        "generation": {
            "instance_id": f"generation-{serial}",
            "content_ids": [expected],
            "content_sha256": hybrid_score._sha([expected]),
            "actual_stop_token_id": 32007,
            "recorded_exact": True,
            "recorded_eos": True,
        },
        "executions": executions,
        "row_cache_artifact": artifact,
        "cache_provenance": None,
        "native_prefill_trace": None,
        "perturbation_norms": {"source": {}, "mapped": {}, "zero": {}},
        "source_zero_intervention": None,
        "runtime_provenance": {
            "model_identity": "phi",
            "source_identity": "qwen",
            "model_artifacts_sha256": _hash("b"),
            "checkpoint_sha256": _hash("c"),
            "device": "cuda:0",
            "process_id": 123,
            "runtime_measure_sha256": _hash("d"),
            "process_artifact_id": "cuda-counterfactual-recipient-123",
            "process_artifact_sha256": _hash("e"),
        },
        "quality_certified": False,
    }
    executions["teacher-original"]["instance_id"] = scores["original"]["instance_id"]
    executions["teacher-counterfactual"]["instance_id"] = scores["counterfactual"]["instance_id"]
    executions["generation"]["instance_id"] = base["generation"]["instance_id"]
    if arm == "split_native":
        base["native_prefill_trace"] = {
            "trace_id": f"prefill-{serial}",
            "source_only": False,
            "cache_present": False,
            "prefix_tokens_forwarded": 3,
            "used_native_prefix": True,
            "generated_native_prefix": True,
            "produced_artifact": artifact,
        }
    if arm == "source_zero":
        base["source_zero_intervention"] = {
            "applied": True,
            "accumulation_dtype": "float32",
            "post_zero_frobenius_norm": 0.0,
            "frobenius_norm": 0.0,
            "max_abs": 0.0,
            "nonzero_count": 0,
        }
        base["cache_provenance"] = {
            "kind": "source_zero",
            "derivation": {"method": "zero-source-mapped-content-to-cache"},
        }
    if arm in hybrid_score.HYBRID_ARMS:
        native_parent = _row_artifact_hash(case_id, variant, "split_native")
        mapped_parent = _row_artifact_hash(case_id, variant, "mapped")
        components = {
            "key_parent": {
                "kind": "split_native" if arm == "oracle_native_k_mapped_v" else "mapped",
                "artifact_sha256": native_parent[0] if arm == "oracle_native_k_mapped_v" else mapped_parent[0],
                "prefix_sha256": native_parent[1] if arm == "oracle_native_k_mapped_v" else mapped_parent[1],
                "component_sha256": _hash("6"),
            },
            "value_parent": {
                "kind": "mapped" if arm == "oracle_native_k_mapped_v" else "split_native",
                "artifact_sha256": mapped_parent[0] if arm == "oracle_native_k_mapped_v" else native_parent[0],
                "prefix_sha256": mapped_parent[1] if arm == "oracle_native_k_mapped_v" else native_parent[1],
                "component_sha256": _hash("9"),
            },
        }
        provenance = {
            "case_id": case_id,
            "variant": variant,
            "kind": "oracle_hybrid",
            "arm": arm,
            "target_identity": "phi",
            "geometry_sha256": _hash("a"),
            "prefix_ids_sha256": hybrid_score._sha([7, 8, 9]),
            "components": components,
        }
        descriptor = {
            **artifact,
            "prefix_length": 3,
            "layer_count": 2,
            "bytes": 384,
            "dtype": "torch.float32",
            "shapes": [[1, 2, 3, 4], [1, 2, 3, 4]],
            "provenance": provenance,
        }
        descriptor["artifact_sha256"] = hybrid_score._sha({
            key: descriptor[key] for key in (
                "artifact_id", "prefix_sha256", "layer_count", "prefix_length",
                "bytes", "dtype", "shapes", "provenance",
            )
        })
        for execution in executions.values():
            evidence = execution["cache_evidence"]
            evidence["artifact_sha256_before"] = descriptor["artifact_sha256"]
            evidence["artifact_sha256_after"] = descriptor["artifact_sha256"]
        base.update({
            "schema": hybrid_score.HYBRID_SCHEMA,
            "inventory": "oracle",
            "row_cache_artifact": descriptor,
            "component_provenance": components,
            "native_prefill_trace": {
                "trace_id": f"prefill-{serial}",
                "source_only": False,
                "cache_present": False,
                "prefix_tokens_forwarded": 3,
                "used_native_prefix": True,
                "generated_native_prefix": True,
                "produced_artifact": {
                    "artifact_id": f"native-parent-{serial}",
                    "artifact_sha256": native_parent[0],
                    "prefix_sha256": native_parent[1],
                },
            },
            "uses_native_target_cache": True,
            "source_only": False,
            "quality_certified": False,
            "promotion_allowed": False,
            "training_allowed": False,
        })
    return base


def _fixtures() -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]],
    dict[str, Any], dict[str, Any],
]:
    selection = _selection()
    selected = set(hybrid_score.select_fixed_case_ids(selection))
    current = []
    historical = []
    serial = 0
    p = {
        "split_native": 2.0,
        "mapped": 0.0,
        "source_zero": 0.0,
        "oracle_native_k_mapped_v": 1.5,
        "oracle_mapped_k_native_v": 0.2,
    }
    for case in selection["cases"]:
        case_id, category = case["id"], case["category"]
        for arm in hybrid_score.HISTORICAL_PRIMARY + hybrid_score.HISTORICAL_AUXILIARY:
            for variant in hybrid_score.VARIANTS:
                value = p.get(arm, 0.0)
                d = value if variant == "original" else -value
                historical.append(_row(case_id, category, arm, variant, d, 10_000 + serial))
                serial += 1
        if case_id in selected:
            for arm in hybrid_score.ARMS:
                for variant in hybrid_score.VARIANTS:
                    d = p[arm] if variant == "original" else -p[arm]
                    current.append(_row(case_id, category, arm, variant, d, serial))
                    serial += 1
    current_index = {
        (row["case_id"], row["arm"], row["variant"]): row for row in current
    }
    for case_id in selected:
        for variant in hybrid_score.VARIANTS:
            native_prefill = current_index[
                (case_id, "split_native", variant)
            ]["native_prefill_trace"]
            for arm in hybrid_score.HYBRID_ARMS:
                current_index[(case_id, arm, variant)]["native_prefill_trace"] = copy.deepcopy(
                    native_prefill
                )
    score = {
        "quality_certified": False,
        "promotion_allowed": False,
        "cases": [
            {
                "case_id": case["id"],
                "exclusions": ["native-invalid"] if case["id"] == "comparison-01" else [],
            }
            for case in selection["cases"]
        ]
    }
    tokenization = {
        "runtime": {
            "primary_eos_id": 32007,
            "accepted_stop_ids": [32007, 32001],
            "generation_stop_ids": [32007, 32001, 32000],
            "pad_token_id": 32000,
            "pad_stop_counts_as_eos": False,
            "source_identity": "qwen",
            "target_identity": "phi",
        },
        "cases": [
            {
                "case_id": case["id"],
                "category": case["category"],
                "suffix": {"ids": [1]},
                "no_context_suffix": {"ids": [1]},
                "geometry": {
                    "original": {"target": {"prefix_token_count": 3, "prefix_ids": [7, 8, 9], "geometry_sha256": _hash("a")}},
                    "counterfactual": {"target": {"prefix_token_count": 3, "prefix_ids": [7, 8, 9], "geometry_sha256": _hash("a")}},
                },
                "gold": {
                    "original": {"content_ids": [10]},
                    "counterfactual": {"content_ids": [11]},
                },
            }
            for case in selection["cases"]
        ],
    }
    return selection, current, historical, score, tokenization


def test_fixed_selection_and_key_dominant_scoring() -> None:
    selection, rows, historical, score, tokenization = _fixtures()
    assert hybrid_score.select_fixed_case_ids(selection) == (
        "comparison-00", "comparison-01", "lookup-00", "lookup-01",
        "prose-00", "prose-01", "relation-00", "relation-01",
    )
    report = hybrid_score.score_probe(rows, historical, selection, tokenization, score)
    assert report["inventory"] == {
        "cases": 8, "variants": 2, "arms": 5, "rows": 80,
        "physical_measurements": 240, "native_captures": 16,
    }
    assert report["eligible_cases"] == 7
    assert report["classification"] == "key-dominant"
    assert report["baseline_replay"]["rows_compared"] == 48
    assert report["quality_certified"] is False
    assert report["promotion_allowed"] is False
    assert report["training_allowed"] is False


def test_actual_cuda_v4_baselines_match_frozen_row_schema() -> None:
    selection = json.loads((DIAGNOSTIC / "selection-v4.json").read_text())
    tokenization = json.loads((DIAGNOSTIC / "tokenization-v1.json").read_text())
    selected = set(hybrid_score.select_fixed_case_ids(selection))
    path = (
        DIAGNOSTIC / "cuda-fp32-v1/retrieved-completion-v4/cuda-v4/recipient/raw-rows.jsonl"
    )
    checked = 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["case_id"] in selected and row["arm"] in hybrid_score.BASELINE_ARMS:
            hybrid_score._validate_baseline(row, row["category"])
            hybrid_score._validate_generation(row, tokenization["runtime"], "actual-v4")
            checked += 1
    assert checked == 48


def test_missing_row_fails_closed() -> None:
    selection, rows, historical, score, tokenization = _fixtures()
    with pytest.raises(hybrid_score.ProbeContractError, match="inventory mismatch"):
        hybrid_score.score_probe(rows[:-1], historical, selection, tokenization, score)


def test_baseline_replay_generation_and_logp_drift_fail() -> None:
    selection, rows, historical, score, tokenization = _fixtures()
    broken = copy.deepcopy(rows)
    baseline = next(row for row in broken if row["arm"] == "mapped")
    baseline["generation"]["content_ids"] = [999]
    baseline["generation"]["content_sha256"] = hybrid_score._sha([999])
    baseline["generation"]["recorded_exact"] = False
    generation_call = baseline["executions"]["generation"]["trace"]["forward_calls"][1]
    generation_call["input_ids"] = [999]
    generation_call["input_sha256"] = hybrid_score._sha([999])
    with pytest.raises(hybrid_score.ProbeContractError, match="generation or stop"):
        hybrid_score.score_probe(broken, historical, selection, tokenization, score)

    broken = copy.deepcopy(rows)
    baseline = next(row for row in broken if row["arm"] == "mapped")
    values = baseline["teacher_scores"]["original"]["token_logps"]
    values[0] -= 0.02
    baseline["teacher_scores"]["original"]["sum_logp"] -= 0.02
    baseline["teacher_scores"]["original"]["mean_logp"] -= 0.01
    with pytest.raises(hybrid_score.ProbeContractError, match="tolerances"):
        hybrid_score.score_probe(broken, historical, selection, tokenization, score)


@pytest.mark.parametrize(
    "mutation", ["provenance", "parent_crosslink", "trace", "nonfinite"]
)
def test_hybrid_evidence_mutations_fail_closed(mutation: str) -> None:
    selection, rows, historical, score, tokenization = _fixtures()
    broken = copy.deepcopy(rows)
    hybrid = next(row for row in broken if row["arm"] == "oracle_native_k_mapped_v")
    if mutation == "provenance":
        hybrid["component_provenance"]["key_parent"]["kind"] = "mapped"
        match = "provenance"
    elif mutation == "parent_crosslink":
        hybrid["component_provenance"]["value_parent"]["artifact_sha256"] = _hash("f")
        descriptor = hybrid["row_cache_artifact"]
        descriptor["artifact_sha256"] = hybrid_score._sha({
            key: descriptor[key] for key in (
                "artifact_id", "prefix_sha256", "layer_count", "prefix_length",
                "bytes", "dtype", "shapes", "provenance",
            )
        })
        for execution in hybrid["executions"].values():
            execution["cache_evidence"]["artifact_sha256_before"] = descriptor["artifact_sha256"]
            execution["cache_evidence"]["artifact_sha256_after"] = descriptor["artifact_sha256"]
        match = "measured baseline parent"
    elif mutation == "trace":
        hybrid["executions"]["generation"]["trace"]["source_only"] = True
        match = "trace semantics"
    else:
        hybrid["teacher_scores"]["original"]["mean_logp"] = float("nan")
        match = "nonfinite"
    with pytest.raises(hybrid_score.ProbeContractError, match=match):
        hybrid_score.score_probe(broken, historical, selection, tokenization, score)


@pytest.mark.parametrize(
    "mutation", ["artifact", "fresh", "trace", "runtime", "uniform_runtime", "logp_count"]
)
def test_global_identity_and_runtime_mutations_fail_closed(mutation: str) -> None:
    selection, rows, historical, score, tokenization = _fixtures()
    broken = copy.deepcopy(rows)
    if mutation == "artifact":
        broken[4]["row_cache_artifact"]["artifact_id"] = broken[2]["row_cache_artifact"]["artifact_id"]
        for execution in broken[4]["executions"].values():
            execution["cache_evidence"]["artifact_id_before"] = broken[2]["row_cache_artifact"]["artifact_id"]
            execution["cache_evidence"]["artifact_id_after"] = broken[2]["row_cache_artifact"]["artifact_id"]
        match = "artifact IDs"
    elif mutation == "fresh":
        broken[1]["executions"]["generation"]["fresh_cache_id"] = broken[0]["executions"]["generation"]["fresh_cache_id"]
        broken[1]["executions"]["generation"]["cache_evidence"]["fresh_cache_id"] = broken[0]["executions"]["generation"]["fresh_cache_id"]
        match = "fresh cache IDs"
    elif mutation == "trace":
        broken[1]["executions"]["generation"]["trace"]["trace_id"] = broken[0]["executions"]["generation"]["trace"]["trace_id"]
        match = "trace IDs"
    elif mutation == "runtime":
        broken[1]["runtime_provenance"]["process_id"] += 1
        match = "process artifact ID"
    elif mutation == "uniform_runtime":
        for row in broken:
            row["runtime_provenance"]["checkpoint_sha256"] = _hash("f")
        match = "differs from frozen replay"
    else:
        broken[0]["teacher_scores"]["original"]["token_logps"].pop()
        broken[0]["teacher_scores"]["original"]["sum_logp"] = broken[0]["teacher_scores"]["original"]["token_logps"][0]
        broken[0]["teacher_scores"]["original"]["mean_logp"] = broken[0]["teacher_scores"]["original"]["token_logps"][0]
        match = "token counts"
    with pytest.raises(hybrid_score.ProbeContractError, match=match):
        hybrid_score.score_probe(broken, historical, selection, tokenization, score)
