from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any

import pytest


SPEC = importlib.util.spec_from_file_location(
    "diagnostic_scorer", Path(__file__).with_name("scorer.py")
)
assert SPEC and SPEC.loader
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


def geometry(side: str, semantic: str) -> dict[str, object]:
    positions = [0, 1, 2]
    prefix = [10, 11, 12]
    question = [20, 21]
    empty = [22]
    body = {
        "cache_shape": [2, 36, 1, 8, 3, 128]
        if side == "source"
        else [2, 32, 1, 32, 3, 96],
        "content_shape": [36, 3, 2048] if side == "source" else [32, 3, 6144],
        "content_dtype": "float32",
        "prefix_token_count": 3,
        "dtype": "float16",
        "token_positions": positions,
        "token_positions_sha256": scorer.token_ids_sha256(positions),
        "semantic_coordinates_sha256": semantic,
        "prefix_ids": prefix,
        "prefix_ids_sha256": scorer.token_ids_sha256(prefix),
        "question_suffix_ids": question,
        "question_suffix_sha256": scorer.token_ids_sha256(question),
        "empty_ids": empty,
        "empty_ids_sha256": scorer.token_ids_sha256(empty),
    }
    return {**body, "geometry_sha256": scorer.tokenization_canonical_sha256(body)}


def case(index: int, category: str) -> dict[str, object]:
    return {
        "id": f"{category}-{index:02d}",
        "category": category,
        "answer": f"answer-{index}",
        "counterfactual_answer": f"counter-{index}",
    }


def fixtures(per_category: int = 8):
    selected = [
        case(index, category)
        for category in scorer.CATEGORIES
        for index in range(per_category)
    ]
    token_cases = []
    for item in selected:
        original, counterfactual = [11], [12, 13]
        token_cases.append(
            {
                "case_id": item["id"],
                "category": item["category"],
                "gold": {
                    "original": {
                        "content_ids": original,
                        "content_count": len(original),
                        "content_sha256": scorer.token_ids_sha256(original),
                    },
                    "counterfactual": {
                        "content_ids": counterfactual,
                        "content_count": len(counterfactual),
                        "content_sha256": scorer.token_ids_sha256(counterfactual),
                    },
                },
                "suffix": {
                    "ids": [20, 21],
                    "count": 2,
                    "sha256": scorer.token_ids_sha256([20, 21]),
                },
                "no_context_suffix": {
                    "ids": [22],
                    "count": 1,
                    "sha256": scorer.token_ids_sha256([22]),
                },
                "source_suffix": {
                    "ids": [30],
                    "count": 1,
                    "sha256": scorer.token_ids_sha256([30]),
                },
                "source_no_context_suffix": {
                    "ids": [31],
                    "count": 1,
                    "sha256": scorer.token_ids_sha256([31]),
                },
                "geometry": {
                    "original": {
                        "source": geometry("source", "source-original"),
                        "target": geometry("target", "target-original"),
                    },
                    "counterfactual": {
                        "source": geometry("source", "source-cf"),
                        "target": geometry("target", "target-cf"),
                    },
                },
            }
        )
    runtime = {
        "vocab_size": 32064,
        "primary_eos_id": 32007,
        "pad_token_id": 32000,
        "generation_stop_ids": [32007, 32001, 32000],
        "accepted_stop_ids": [32007, 32001],
        "pad_stop_counts_as_eos": False,
        "dtype": "float16",
        "source_identity": scorer.SOURCE_IDENTITY,
        "target_identity": scorer.TARGET_IDENTITY,
    }
    tokenization = {
        "schema": scorer.TOKENIZATION_SCHEMA,
        "runtime": runtime,
        "cases": token_cases,
    }
    case_ids = [item["id"] for item in selected]
    primary = scorer._inventory(case_ids, scorer.PRIMARY_ARMS, "primary")
    auxiliary = scorer._inventory(case_ids, scorer.AUXILIARY_ARMS, "auxiliary")
    protocol = {
        "protocol_sha256": "test-protocol",
        "runtime": runtime,
        "inventory": {
            "primary": primary,
            "auxiliary": auxiliary,
            "control_roles": {
                "split_native": {"inventory": "primary", "arm": "split_native"},
                "full_native": {"inventory": "auxiliary", "arm": "full_native"},
                "zero_target": {"inventory": "auxiliary", "arm": "zero_target"},
                "no_context": {"inventory": "auxiliary", "arm": "no_context"},
            },
            "aliases": scorer._aliases(case_ids),
            "expected_physical_rows": len(primary) + len(auxiliary),
            "expected_primary_rows": len(primary),
            "expected_auxiliary_rows": len(auxiliary),
            "expected_alias_rows": 0,
        },
        "thresholds": copy.deepcopy(scorer.THRESHOLDS),
        "interpretation_limits": ["runtime unimplemented"],
    }
    return protocol, {"cases": selected}, tokenization


def norm_block(name: str, ratio: float) -> dict[str, Any]:
    model, count = scorer.NORM_SPECS[name]
    layers = [
        {"layer": index, "diff_norm": ratio, "a_norm": 1.0, "b_norm": 1.0, "r": ratio}
        for index in range(count)
    ]
    root = count**0.5
    return {
        "model": model,
        "layer_count": count,
        "accumulation_dtype": "float32",
        "ordered_layers": layers,
        "aggregate": {
            "diff_norm": ratio * root,
            "a_norm": root,
            "b_norm": root,
            "r": ratio,
        },
    }


def score_block(instance_id: str, content: list[int], mean: float) -> dict[str, object]:
    ids = content + [scorer.PRIMARY_EOS_ID]
    token_logps = [mean] * len(ids)
    return {
        "instance_id": instance_id,
        "content_ids": content,
        "ids": ids,
        "content_count": len(content),
        "total_count": len(ids),
        "token_logps": token_logps,
        "sum_logp": sum(token_logps),
        "mean_logp": mean,
        "ids_sha256": scorer.token_ids_sha256(ids),
    }


def rows(protocol, selection, tokenization):
    token_cases = {item["case_id"]: item for item in tokenization["cases"]}
    d_values = {
        ("split_native", "original"): 0.20,
        ("split_native", "counterfactual"): -0.20,
        ("mapped", "original"): 0.15,
        ("mapped", "counterfactual"): -0.15,
        ("source_zero", "original"): 0.05,
        ("source_zero", "counterfactual"): -0.05,
        ("full_native", "original"): 0.20,
        ("full_native", "counterfactual"): -0.20,
    }
    norm_evidence = {
        "source": norm_block("source", 0.10),
        "mapped": norm_block("mapped", 0.05),
        "zero": norm_block("zero", 0.01),
    }
    output = []
    inventory = protocol["inventory"]["primary"] + protocol["inventory"]["auxiliary"]
    for serial, item in enumerate(inventory):
        inventory_name, case_id, arm, variant = (
            item["inventory"],
            item["case_id"],
            item["arm"],
            item["variant"],
        )
        token_case = token_cases[case_id]
        d_value = d_values.get((arm, variant), 0.0)
        original_mean, counter_mean = -1.0 + d_value / 2.0, -1.0 - d_value / 2.0
        cache_present = arm in {"split_native", "mapped", "source_zero", "zero_target"}
        expected_content = token_case["gold"][variant]["content_ids"]
        suffix_ids = (
            token_case["no_context_suffix"]["ids"]
            if arm == "no_context"
            else token_case["suffix"]["ids"]
        )
        prefix_ids = token_case["geometry"][variant]["target"]["prefix_ids"]
        row_artifact = (
            {
                "artifact_id": f"artifact-{serial}",
                "artifact_sha256": f"artifact-sha-{serial}",
                "prefix_sha256": f"prefix-sha-{serial}",
            }
            if cache_present
            else None
        )
        executions, instance_names = {}, {}
        for role in ("teacher-original", "teacher-counterfactual", "generation"):
            instance = f"instance-{serial}-{role}"
            instance_names[role] = instance
            trace = {
                "trace_id": f"trace-{serial}-{role}",
                "source_only": arm in {"mapped", "source_zero"},
                "cache_present": cache_present,
                "prefix_tokens_forwarded": 3 if arm == "full_native" else 0,
                "used_native_prefix": arm == "full_native",
                "generated_native_prefix": arm == "full_native",
                "initial_cache_length": 3 if cache_present else 0,
            }
            if role.startswith("teacher-"):
                teacher = role.removeprefix("teacher-")
                initial = [*suffix_ids, *token_case["gold"][teacher]["content_ids"]]
                if arm == "full_native":
                    initial = [*prefix_ids, *initial]
                call_inputs = [initial]
            else:
                initial = [*suffix_ids]
                if arm == "full_native":
                    initial = [*prefix_ids, *initial]
                call_inputs = [initial, *[[token] for token in expected_content]]
            trace["forward_calls"] = [
                {
                    "call_index": index,
                    "input_ids": ids,
                    "input_sha256": scorer.token_ids_sha256(ids),
                    "cache_present_before": cache_present if index == 0 else True,
                    "cache_present_after": True,
                    "prefix_tokens_forwarded": len(prefix_ids)
                    if index == 0 and arm == "full_native"
                    else 0,
                    "source_only": arm in {"mapped", "source_zero"},
                }
                for index, ids in enumerate(call_inputs)
            ]
            record = {
                "instance_id": instance,
                "fresh_cache_id": f"fresh-{serial}-{role}",
                "trace": trace,
            }
            if cache_present:
                assert row_artifact is not None
                record["cache_evidence"] = {
                    "artifact_id_before": row_artifact["artifact_id"],
                    "artifact_id_after": row_artifact["artifact_id"],
                    "artifact_sha256_before": row_artifact["artifact_sha256"],
                    "artifact_sha256_after": row_artifact["artifact_sha256"],
                    "prefix_sha256_before": row_artifact["prefix_sha256"],
                    "prefix_sha256_after": row_artifact["prefix_sha256"],
                }
            executions[role] = record
        native_prefill = None
        if arm == "split_native":
            native_prefill = {
                "trace_id": f"prefill-trace-{serial}",
                "source_only": False,
                "cache_present": False,
                "prefix_tokens_forwarded": len(prefix_ids),
                "used_native_prefix": True,
                "generated_native_prefix": True,
                "initial_cache_length": 0,
                "produced_artifact": row_artifact,
                "forward_calls": [
                    {
                        "call_index": 0,
                        "input_ids": prefix_ids,
                        "input_sha256": scorer.token_ids_sha256(prefix_ids),
                        "cache_present_before": False,
                        "cache_present_after": True,
                        "prefix_tokens_forwarded": len(prefix_ids),
                        "source_only": False,
                    }
                ],
            }
        output.append(
            {
                "schema": scorer.ROW_SCHEMA,
                **item,
                "category": next(
                    case_["category"]
                    for case_ in selection["cases"]
                    if case_["id"] == case_id
                ),
                "suffix": copy.deepcopy(
                    token_case["no_context_suffix"]
                    if arm == "no_context"
                    else token_case["suffix"]
                ),
                "geometry": copy.deepcopy(token_case["geometry"][variant]),
                "teacher_scores": {
                    "original": score_block(
                        instance_names["teacher-original"],
                        token_case["gold"]["original"]["content_ids"],
                        original_mean,
                    ),
                    "counterfactual": score_block(
                        instance_names["teacher-counterfactual"],
                        token_case["gold"]["counterfactual"]["content_ids"],
                        counter_mean,
                    ),
                },
                "generation": {
                    "instance_id": instance_names["generation"],
                    "content_ids": copy.deepcopy(expected_content),
                    "content_sha256": scorer.token_ids_sha256(expected_content),
                    "actual_stop_token_id": 32007,
                    "recorded_exact": True,
                    "recorded_eos": True,
                },
                "executions": executions,
                "row_cache_artifact": row_artifact,
                "native_prefill_trace": native_prefill,
                "perturbation_norms": copy.deepcopy(norm_evidence)
                if inventory_name == "primary"
                else None,
                "source_zero_intervention": {
                    "applied": True,
                    "accumulation_dtype": "float32",
                    "post_zero_frobenius_norm": 0.0,
                }
                if arm == "source_zero"
                else None,
                "zero_target_intervention": {
                    "applied": True,
                    "post_zero_frobenius_norm": 0.0,
                }
                if arm == "zero_target"
                else None,
            }
        )
    return output


def find(rows_, inventory, case_id, arm, variant):
    return next(
        row
        for row in rows_
        if (row["inventory"], row["case_id"], row["arm"], row["variant"])
        == (inventory, case_id, arm, variant)
    )


def test_tokenization_contract_and_geometry_digests():
    _, selection, tokenization = fixtures()
    scorer._validate_tokenization(tokenization, selection["cases"])
    broken = copy.deepcopy(tokenization)
    broken["cases"][0]["geometry"]["original"]["source"]["prefix_token_count"] = 4
    with pytest.raises(scorer.ContractError, match="digest mismatch"):
        scorer._validate_tokenization(broken, selection["cases"])


def test_selection_is_fixed_category_then_lexicographic_without_outcomes():
    source = [
        case(index, category)
        for category in reversed(scorer.CATEGORIES)
        for index in reversed(range(10))
    ]
    selected = scorer.select_cases(source)
    assert [item["category"] for item in selected] == [
        category for category in scorer.CATEGORIES for _ in range(8)
    ]
    assert [item["id"] for item in selected] == [
        item["id"] for item in scorer.select_cases(list(reversed(source)))
    ]


def test_frozen_v4_selection_protocol_and_tokenization_load_together():
    folder = Path(__file__).parent
    protocol, selection, tokenization = scorer.load_protocol(
        folder / "protocol-v4.json"
    )
    assert len(selection["cases"]) == 32
    assert len(protocol["inventory"]["primary"]) == 192
    assert len(protocol["inventory"]["auxiliary"]) == 192
    assert tokenization["runtime"]["primary_eos_id"] == 32007
    assert tokenization["runtime"]["pad_stop_counts_as_eos"] is False


def test_scoring_null_subtraction_and_classification():
    protocol, selection, tokenization = fixtures()
    report = scorer.score_rows(
        protocol, selection, tokenization, rows(protocol, selection, tokenization)
    )
    first = report["cases"][0]
    assert first["S_native"] == pytest.approx(0.4)
    assert first["S_mapped"] == pytest.approx(0.3)
    assert first["S_zero"] == pytest.approx(0.1)
    assert first["R"] == pytest.approx(0.5)
    assert first["E"] == pytest.approx(0.4)
    assert report["aggregate"]["classification"] == "receiver-visible-aligned"
    assert all(
        value == pytest.approx(0.4)
        for value in report["aggregate"]["category_median_E"].values()
    )


def test_native_full_parity_failure_excludes_case_and_reports_reason():
    protocol, selection, tokenization = fixtures()
    evidence = rows(protocol, selection, tokenization)
    case_ids = [
        item["id"] for item in selection["cases"] if item["category"] == "comparison"
    ][:5]
    for case_id in case_ids:
        full = find(evidence, "auxiliary", case_id, "full_native", "original")
        score = full["teacher_scores"]["original"]
        score["token_logps"] = [value - 0.011 for value in score["token_logps"]]
        score["sum_logp"] = sum(score["token_logps"])
        score["mean_logp"] = score["sum_logp"] / len(score["token_logps"])
    report = scorer.score_rows(protocol, selection, tokenization, evidence)
    item = next(item for item in report["cases"] if item["case_id"] == case_ids[0])
    assert item["native_full_parity"]["max_token_logp_abs"] == pytest.approx(0.011)
    assert item["native_full_parity"]["reasons"] == ["teacher-token-logp-delta"]
    assert "native-full-parity-failed" in item["exclusions"]
    assert report["aggregate"]["eligible_by_category"]["comparison"] == 3
    assert report["aggregate"]["native_full_parity_failures"] == 5
    assert report["aggregate"]["classification"] == "ambiguous-insufficient"


def test_independent_norm_counts_fp32_and_aggregate_recomputation():
    block = norm_block("source", 0.1)
    assert scorer._validate_norm_block(block, "source") == pytest.approx(0.1)
    block["aggregate"]["diff_norm"] = 0.2
    with pytest.raises(scorer.ContractError, match="sqrt"):
        scorer._validate_norm_block(block, "source")
    block = norm_block("mapped", 0.1)
    block["accumulation_dtype"] = "float16"
    with pytest.raises(scorer.ContractError, match="FP32"):
        scorer._validate_norm_block(block, "mapped")


@pytest.mark.parametrize(
    ("a_norm", "b_norm", "diff_norm", "message"),
    [
        (3.0, 1.0, 1.0, "lower triangle"),
        (1.0, 1.0, 3.0, "upper triangle"),
        (0.0, 0.0, 1e-20, "exactly zero difference"),
    ],
)
def test_norm_triangle_and_exact_zero_bounds(a_norm, b_norm, diff_norm, message):
    block = norm_block("mapped", 0.1)
    layer = block["ordered_layers"][0]
    layer.update(a_norm=a_norm, b_norm=b_norm, diff_norm=diff_norm)
    layer["r"] = scorer.relative_norm(diff_norm, a_norm, b_norm)
    with pytest.raises(scorer.ContractError, match=message):
        scorer._validate_norm_block(block, "mapped")


def test_execution_records_are_exact_unique_and_cache_immutable():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    evidence[0]["executions"]["extra"] = copy.deepcopy(
        evidence[0]["executions"]["generation"]
    )
    with pytest.raises(scorer.ContractError, match="exactly three"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    evidence[1]["executions"]["generation"]["fresh_cache_id"] = evidence[0][
        "executions"
    ]["generation"]["fresh_cache_id"]
    with pytest.raises(scorer.ContractError, match="fresh cache IDs"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    evidence[0]["executions"]["generation"]["cache_evidence"]["prefix_sha256_after"] = (
        "mutated"
    )
    with pytest.raises(scorer.ContractError, match="immutable cache proof"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_every_mapped_call_is_source_only_and_split_native_has_cache():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    case_id = selection["cases"][0]["id"]
    find(evidence, "primary", case_id, "mapped", "original")["executions"][
        "teacher-original"
    ]["trace"]["source_only"] = False
    with pytest.raises(scorer.ContractError, match="leaked"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    find(evidence, "primary", case_id, "source_zero", "original")["executions"][
        "generation"
    ]["trace"]["forward_calls"][0]["source_only"] = False
    with pytest.raises(scorer.ContractError, match="cache/source-only"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    find(evidence, "primary", case_id, "split_native", "original")["executions"][
        "generation"
    ]["trace"]["cache_present"] = False
    with pytest.raises(scorer.ContractError, match="split-native"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    find(evidence, "primary", case_id, "split_native", "original")["executions"][
        "generation"
    ]["trace"]["used_native_prefix"] = True
    with pytest.raises(scorer.ContractError, match="scoring trace semantics"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_source_zero_preserves_variant_geometry_and_proves_exact_zero():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    case_id = selection["cases"][0]["id"]
    zero = find(evidence, "primary", case_id, "source_zero", "counterfactual")
    zero["geometry"] = copy.deepcopy(tokenization["cases"][0]["geometry"]["original"])
    with pytest.raises(scorer.ContractError, match="tokenization binding"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    zero = find(evidence, "primary", case_id, "source_zero", "counterfactual")
    zero["source_zero_intervention"]["post_zero_frobenius_norm"] = 1e-12
    with pytest.raises(scorer.ContractError, match="exact-zero"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_gold_is_bound_forbids_pad_and_recomputes_nonpositive_logps():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    score = evidence[0]["teacher_scores"]["original"]
    score["content_ids"], score["ids"] = [32000], [32000, 32007]
    score["ids_sha256"] = scorer.token_ids_sha256(score["ids"])
    with pytest.raises(scorer.ContractError, match="bound gold"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    score = evidence[0]["teacher_scores"]["original"]
    score["token_logps"][0] = 1e-5
    score["sum_logp"] = sum(score["token_logps"])
    score["mean_logp"] = score["sum_logp"] / len(score["token_logps"])
    with pytest.raises(scorer.ContractError, match="positive"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_generation_exact_and_eos_are_token_derived_pad_is_not_valid_eos():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    generation = evidence[0]["generation"]
    generation["actual_stop_token_id"], generation["recorded_eos"] = 32000, False
    scorer.validate_rows(protocol, selection, tokenization, evidence)
    generation["recorded_eos"] = True
    with pytest.raises(scorer.ContractError, match="flags disagree"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    evidence[0]["generation"]["actual_stop_token_id"] = 123
    with pytest.raises(scorer.ContractError, match="invalid actual stop token"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    generation = evidence[-1]["generation"]
    generation["actual_stop_token_id"] = None
    generation["recorded_eos"] = False
    evidence[-1]["executions"]["generation"]["trace"]["forward_calls"].pop()
    scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_generation_mismatch_is_computed_on_eligible_mapped_cases():
    protocol, selection, tokenization = fixtures()
    evidence = rows(protocol, selection, tokenization)
    for row in evidence:
        if row["inventory"] == "primary" and row["arm"] == "mapped":
            row["generation"]["content_ids"] = [999]
            row["generation"]["content_sha256"] = scorer.token_ids_sha256([999])
            row["generation"]["recorded_exact"] = False
            calls = row["executions"]["generation"]["trace"]["forward_calls"]
            row["executions"]["generation"]["trace"]["forward_calls"] = [
                calls[0],
                {
                    **calls[1],
                    "call_index": 1,
                    "input_ids": [999],
                    "input_sha256": scorer.token_ids_sha256([999]),
                },
            ]
    report = scorer.score_rows(protocol, selection, tokenization, evidence)
    assert (
        report["aggregate"]["eligible_mapped_generation"]["mapped_exact_eos_rate"]
        == 0.0
    )
    assert report["aggregate"]["classification"].endswith(
        "conditional-signal-generation-mismatch"
    )


def test_auxiliary_teacher_instance_mapping_and_row_artifact_binding():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    case_id = selection["cases"][0]["id"]
    full = find(evidence, "auxiliary", case_id, "full_native", "original")
    full["executions"]["teacher-original"]["instance_id"] = "wrong-instance"
    with pytest.raises(scorer.ContractError, match="teacher execution ID"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    mapped = find(evidence, "primary", case_id, "mapped", "original")
    mapped["executions"]["generation"]["cache_evidence"]["artifact_id_before"] = (
        "unbound-artifact"
    )
    mapped["executions"]["generation"]["cache_evidence"]["artifact_id_after"] = (
        "unbound-artifact"
    )
    with pytest.raises(scorer.ContractError, match="row-bound cache artifact"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_row_artifact_ids_cannot_be_reused_or_change_identity():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    first, second = evidence[0], evidence[1]
    second["row_cache_artifact"] = copy.deepcopy(first["row_cache_artifact"])
    with pytest.raises(scorer.ContractError, match="reused across physical rows"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    first, second = evidence[0], evidence[1]
    second["row_cache_artifact"]["artifact_id"] = first["row_cache_artifact"][
        "artifact_id"
    ]
    with pytest.raises(scorer.ContractError, match="conflicting content identity"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_forward_call_inputs_cache_transitions_and_native_prefill_are_bound():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    case_id = selection["cases"][0]["id"]
    mapped = find(evidence, "primary", case_id, "mapped", "original")
    call = mapped["executions"]["teacher-original"]["trace"]["forward_calls"][0]
    call["input_ids"] = [999]
    call["input_sha256"] = scorer.token_ids_sha256([999])
    with pytest.raises(scorer.ContractError, match="forward-call input"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    mapped = find(evidence, "primary", case_id, "mapped", "original")
    mapped["executions"]["generation"]["trace"]["forward_calls"][1][
        "cache_present_before"
    ] = False
    with pytest.raises(scorer.ContractError, match="cache/source-only"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    split = find(evidence, "primary", case_id, "split_native", "original")
    split["native_prefill_trace"]["produced_artifact"] = {
        **split["row_cache_artifact"],
        "artifact_sha256": "wrong",
    }
    with pytest.raises(scorer.ContractError, match="prefill trace/artifact"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_protocol_thresholds_are_consumed_for_labels_and_aggregate():
    protocol, selection, tokenization = fixtures()
    protocol["thresholds"]["r_aligned_min"] = 0.6
    report = scorer.score_rows(
        protocol, selection, tokenization, rows(protocol, selection, tokenization)
    )
    assert report["aggregate"]["R_label_fractions"]["intermediate"] == 1.0
    assert report["aggregate"]["classification"] == "ambiguous"


def test_category_minimum_and_exclusion_counts_fail_closed():
    protocol, selection, tokenization = fixtures()
    evidence = rows(protocol, selection, tokenization)
    category_ids = [
        item["id"] for item in selection["cases"] if item["category"] == "comparison"
    ]
    for case_id in category_ids[3:]:
        for arm in scorer.PRIMARY_ARMS:
            for variant in scorer.VARIANTS:
                find(evidence, "primary", case_id, arm, variant)["perturbation_norms"][
                    "source"
                ] = norm_block("source", 0.0009)
    report = scorer.score_rows(protocol, selection, tokenization, evidence)
    assert report["aggregate"]["eligible_by_category"]["comparison"] == 3
    assert report["aggregate"]["exclusion_counts"] == {
        "source-perturbation-below-threshold": 5
    }
    assert report["aggregate"]["classification"] == "ambiguous-insufficient"


def test_auxiliary_semantics_and_distinct_no_context_suffix_enforced():
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    case_id = selection["cases"][0]["id"]
    find(evidence, "auxiliary", case_id, "full_native", "original")["executions"][
        "generation"
    ]["trace"]["prefix_tokens_forwarded"] = 0
    with pytest.raises(scorer.ContractError, match="full-native"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
    evidence = rows(protocol, selection, tokenization)
    find(evidence, "auxiliary", case_id, "no_context", "original")["suffix"] = (
        copy.deepcopy(tokenization["cases"][0]["suffix"])
    )
    with pytest.raises(scorer.ContractError, match="suffix"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "extra"])
def test_exact_inventory_rejects_missing_duplicates_and_extras(kind):
    protocol, selection, tokenization = fixtures(1)
    evidence = rows(protocol, selection, tokenization)
    if kind == "missing":
        evidence.pop()
    elif kind == "duplicate":
        evidence.append(copy.deepcopy(evidence[0]))
    else:
        extra = copy.deepcopy(evidence[0])
        extra["case_id"] = "extra"
        evidence.append(extra)
    with pytest.raises(scorer.ContractError):
        scorer.validate_rows(protocol, selection, tokenization, evidence)


def test_wrong_source_is_alias_only_without_physical_row():
    protocol, selection, tokenization = fixtures(1)
    alias = protocol["inventory"]["aliases"][0]
    assert alias["physical_rerun"] is False
    assert alias["target"]["arm"] == "mapped"
    evidence = rows(protocol, selection, tokenization)
    wrong = copy.deepcopy(evidence[0])
    wrong["arm"] = "wrong_source"
    evidence.append(wrong)
    with pytest.raises(scorer.ContractError, match="inventory mismatch"):
        scorer.validate_rows(protocol, selection, tokenization, evidence)
