from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest


PATH = Path(__file__).with_name("score_development.py")
SPEC = importlib.util.spec_from_file_location("diversity_score_development", PATH)
assert SPEC is not None and SPEC.loader is not None
SCORER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SCORER
SPEC.loader.exec_module(SCORER)


def digest(label: str) -> str:
    import hashlib

    return hashlib.sha256(label.encode()).hexdigest()


def cases_fixture() -> list[dict]:
    cases = []
    colors = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
    for base in range(32):
        facts = [
            {"name": f"box{base}_{query}", "color": colors[query]}
            for query in range(8)
        ]
        identity = SCORER._canonical_sha(
            sorted((fact["name"], fact["color"]) for fact in facts)
        )
        for bucket in SCORER.BUCKETS:
            document = f"dev-{base}-t{bucket:04d}"
            for query in range(8):
                other = (query + 1) % 8
                wrong_facts = copy.deepcopy(facts)
                wrong_facts[query]["color"], wrong_facts[other]["color"] = (
                    wrong_facts[other]["color"], wrong_facts[query]["color"]
                )
                cases.append({
                    "id": f"{document}-q{query}",
                    "base_id": f"base-{base}",
                    "evaluation_base_id": document,
                    "bucket": bucket,
                    "evaluation_query_index": query,
                    "query_record_index": query,
                    "facts": facts,
                    "wrong_facts": wrong_facts,
                    "base_facts_sha256": identity,
                    "wrong_facts_sha256": SCORER._canonical_sha(
                        sorted((fact["name"], fact["color"]) for fact in wrong_facts)
                    ),
                    "answer": facts[query]["color"],
                    "wrong_answer": wrong_facts[query]["color"],
                    "source_prefix_tokens": bucket + 5,
                    "target_prefix_tokens": bucket,
                    "target_suffix_tokens": 3,
                    "target_empty_tokens": 2,
                    "source_prefix_ids_sha256": digest(f"sp-{document}"),
                    "source_wrong_prefix_ids_sha256": digest(f"sw-{document}-{query}"),
                    "target_prefix_ids_sha256": digest(f"tp-{document}"),
                    "target_wrong_prefix_ids_sha256": digest(f"tw-{document}-{query}"),
                    "target_suffix_ids_sha256": digest(f"ts-{document}-{query}"),
                    "target_full_ids_sha256": digest(f"tf-{document}-{query}"),
                    "target_wrong_full_ids_sha256": digest(f"twrong-{document}-{query}"),
                    "target_empty_ids_sha256": digest(f"te-{document}-{query}"),
                })
    return cases


def row_answer(
    label: str, arm: str, position: int, bucket: int, case: dict
) -> str:
    if arm in ("wrong_native", "wrong_source"):
        return case["wrong_answer"]
    if arm in ("targetzero", "no_context", "sourcezero"):
        return "unknown"
    if arm != "mapped":
        return case["answer"]
    step = int(label.split("-")[2])
    limits = {0: 230, 128: 230 if bucket < 512 else 240, 256: 225, 384: 220, 512: 215}
    return case["answer"] if position < limits[step] else "unknown"


def evidence(cases: list[dict], label: str) -> dict[str, list[dict]]:
    arm = SCORER._measurement_arm(label)
    rows, target, source, sourcezero, targetzero = [], [], [], [], []
    bucket_positions = {bucket: 0 for bucket in SCORER.BUCKETS}
    for case in cases:
        position = bucket_positions[case["bucket"]]
        bucket_positions[case["bucket"]] += 1
        answer = row_answer(label, arm, position, case["bucket"], case)
        vocabulary = {
            "red": 1, "blue": 2, "green": 3, "yellow": 4, "white": 5,
            "black": 6, "purple": 7, "orange": 8, "unknown": 9,
        }
        token = vocabulary[answer]
        if arm in ("native", "wrong_native"):
            target_input = case["target_prefix_tokens"] + case["target_suffix_tokens"]
        elif arm == "no_context":
            target_input = case["target_empty_tokens"]
        else:
            target_input = case["target_suffix_tokens"]
        lengths = [target_input, 1]
        if arm == "split_native":
            lengths.insert(0, case["target_prefix_tokens"])
        rows.append({
            "case": case["id"],
            "measurement": label,
            "arm": arm,
            "raw_arm": SCORER.RAW_ARMS.get(arm, arm),
            "answer": answer,
            "gold": case["answer"],
            "counterfactual_gold": case["wrong_answer"],
            "terminated": True,
            "generated_tokens": [token],
            "correct": answer == case["answer"],
            "counterfactual_correct": answer == case["wrong_answer"],
            "gold_first_token_nll": 0.01 + (0.001 if label.endswith("00128-mapped") else 0),
            "target_forward_lengths": lengths,
            "target_input_tokens": target_input,
            "target_prefix_tokens": case["target_prefix_tokens"],
            "source_tokens": case["source_prefix_tokens"] if arm in SCORER.SOURCE_ARMS else 0,
            "target_context_prefilled": arm in ("native", "split_native", "wrong_native"),
        })
        prompt_field = {
            "native": "target_full_ids_sha256",
            "wrong_native": "target_wrong_full_ids_sha256",
            "no_context": "target_empty_ids_sha256",
            "split_native": "target_prefix_ids_sha256",
        }.get(arm, "target_suffix_ids_sha256")
        if arm in SCORER.SOURCE_ARMS:
            first_cache = case["target_prefix_tokens"]
            cache_base = case["target_prefix_tokens"] + case["target_suffix_tokens"]
        else:
            first_cache = None
            cache_base = target_input
        target.append({
            "measurement": label, "arm": arm, "case_id": case["id"], "batch_size": 1,
            "input_tokens": lengths[0], "has_cache": first_cache is not None,
            "cache_length": first_cache, "input_ids_sha256": case[prompt_field],
        })
        if arm == "split_native":
            target.append({
                "measurement": label, "arm": arm, "case_id": case["id"], "batch_size": 1,
                "input_tokens": case["target_suffix_tokens"], "has_cache": True,
                "cache_length": case["target_prefix_tokens"],
                "input_ids_sha256": case["target_suffix_ids_sha256"],
            })
            cache_base = case["target_prefix_tokens"] + case["target_suffix_tokens"]
        target.append({
            "measurement": label, "arm": arm, "case_id": case["id"], "batch_size": 1,
            "input_tokens": 1, "has_cache": True, "cache_length": cache_base,
            "input_ids_sha256": SCORER._ids_digest([token]),
        })
        if arm in SCORER.SOURCE_ARMS:
            source_field = (
                "source_wrong_prefix_ids_sha256"
                if arm == "wrong_source" else "source_prefix_ids_sha256"
            )
            source.append({
                "measurement": label, "arm": arm, "case_id": case["id"], "batch_size": 1,
                "input_tokens": case["source_prefix_tokens"], "has_cache": False,
                "cache_length": None, "input_ids_sha256": case[source_field],
            })
        if arm == "sourcezero":
            sourcezero.append({
                "measurement": label, "arm": arm, "case_id": case["id"],
                "adapter_input_abs_max": 0.0,
            })
        if arm == "targetzero":
            targetzero.append({
                "measurement": label, "arm": arm, "case_id": case["id"],
                "target_content_abs_max": 0.0,
            })
    return {
        "rows": rows,
        "target_forwards": target,
        "source_forwards": source,
        "sourcezero_pre_mapper": sourcezero,
        "targetzero_pre_cache": targetzero,
    }


def matrix():
    cases = cases_fixture()
    measurements = {
        label: evidence(cases, label) for label in SCORER.measurement_labels()
    }
    return cases, measurements, SCORER.expected_reuse(128)


def test_complete_matrix_reuses_real_measurements_and_passes_frozen_gates():
    cases, measurements, reuse = matrix()
    result = SCORER.score_development(
        cases, measurements, selected_step=128, reuse=reuse
    )
    assert result["development_count_gates_passed"]
    assert result["unique_measured_rows"] == 14_336
    assert result["mapped_exact_eos_deltas"] == {
        "90": 0, "256": 0, "512": 10, "1024": 10
    }
    assert result["reuse"]["baseline"]["native"] == "reference-native"
    assert result["reuse"]["selected"]["native"] == "reference-native"
    assert result["reuse"]["baseline"]["mapped"] == "selection-step-00000-mapped"
    assert result["reuse"]["selected"]["mapped"] == "selection-step-00128-mapped"
    assert not result["quality_certified"] and not result["route_qualification"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong_arm", "wrong_case"])
def test_missing_duplicate_wrong_arm_or_case_fails_closed(mutation):
    cases, measurements, reuse = matrix()
    label = "selection-step-00128-mapped"
    rows = measurements[label]["rows"]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif mutation == "wrong_arm":
        rows[0]["arm"] = "native"
    else:
        rows[0]["case"] = "unknown"
    with pytest.raises(ValueError):
        SCORER.score_development(cases, measurements, selected_step=128, reuse=reuse)


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        ("selection-step-00128-mapped", "selection-step-00256-mapped"),
        ("selected-wrong_source", "baseline-wrong_source"),
    ],
)
def test_deepcopied_measurement_group_cannot_be_relabelled_by_container(
    source, destination
):
    cases, measurements, reuse = matrix()
    measurements[destination] = copy.deepcopy(measurements[source])
    with pytest.raises(ValueError, match="measurement provenance"):
        SCORER.score_development(
            cases, measurements, selected_step=128, reuse=reuse
        )


def test_exact_answer_requires_eos_and_flags_cannot_be_forged():
    cases, measurements, reuse = matrix()
    row = measurements["selection-step-00128-mapped"]["rows"][0]
    row.update(
        terminated=False,
        generated_tokens=[1] * 8,
        target_forward_lengths=[3] + [1] * 7,
        correct=True,
    )
    hooks = measurements["selection-step-00128-mapped"]["target_forwards"]
    first_case = row["case"]
    hooks[:] = [hook for hook in hooks if hook["case_id"] != first_case]
    case = cases[0]
    hooks[0:0] = [{
        "measurement": "selection-step-00128-mapped", "arm": "mapped",
        "case_id": first_case, "batch_size": 1,
        "input_tokens": 3, "has_cache": True, "cache_length": case["target_prefix_tokens"],
        "input_ids_sha256": case["target_suffix_ids_sha256"],
    }] + [{
        "measurement": "selection-step-00128-mapped", "arm": "mapped",
        "case_id": first_case, "batch_size": 1,
        "input_tokens": 1, "has_cache": True,
        "cache_length": case["target_prefix_tokens"] + 3 + offset,
        "input_ids_sha256": SCORER._ids_digest([1]),
    } for offset in range(7)]
    with pytest.raises(ValueError, match="correctness"):
        SCORER.score_development(cases, measurements, selected_step=128, reuse=reuse)


def test_gates_are_finite_and_reuse_or_selection_cannot_change():
    cases, measurements, reuse = matrix()
    failures = [
        row for row in measurements["selected-wrong_source"]["rows"]
        if row["target_prefix_tokens"] == 512
    ][:49]
    for row in failures:
        row.update(answer=row["gold"], correct=True, counterfactual_correct=False)
    result = SCORER.score_development(
        cases, measurements, selected_step=128, reuse=reuse
    )
    assert not result["development_count_gates_passed"]
    assert not result["gates"][
        "selected_wrong_source_long_swapped_at_least_208"
    ]

    cases, measurements, reuse = matrix()
    reuse["selected"]["native"] = "selection-step-00128-mapped"
    with pytest.raises(ValueError, match="reuse"):
        SCORER.score_development(cases, measurements, selected_step=128, reuse=reuse)
    cases, measurements, reuse = matrix()
    with pytest.raises(ValueError, match="selection rule"):
        SCORER.score_development(cases, measurements, selected_step=256, reuse=SCORER.expected_reuse(256))


def test_source_only_and_physical_zero_journals_are_mandatory():
    cases, measurements, reuse = matrix()
    measurements["selection-step-00128-mapped"]["source_forwards"][0][
        "input_ids_sha256"
    ] = "0" * 64
    with pytest.raises(ValueError, match="source-only"):
        SCORER.score_development(cases, measurements, selected_step=128, reuse=reuse)

    cases, measurements, reuse = matrix()
    measurements["selected-sourcezero"]["sourcezero_pre_mapper"][0][
        "adapter_input_abs_max"
    ] = 0.01
    with pytest.raises(ValueError, match="physically zero"):
        SCORER.score_development(cases, measurements, selected_step=128, reuse=reuse)

    cases, measurements, reuse = matrix()
    measurements["reference-targetzero"]["targetzero_pre_cache"][0][
        "target_content_abs_max"
    ] = 0.01
    with pytest.raises(ValueError, match="physically zero"):
        SCORER.score_development(cases, measurements, selected_step=128, reuse=reuse)


def test_weak_baseline_controls_are_descriptive_but_still_require_valid_journals():
    cases, measurements, reuse = matrix()
    for label in ("baseline-wrong_source", "baseline-sourcezero"):
        for row in measurements[label]["rows"]:
            row.update(
                answer=row["gold"], correct=True, counterfactual_correct=False
            )
            token = {
                "red": 1, "blue": 2, "green": 3, "yellow": 4,
                "white": 5, "black": 6, "purple": 7, "orange": 8,
            }[row["gold"]]
            row["generated_tokens"] = [token]
        by_case = {
            row["case"]: row for row in measurements[label]["rows"]
        }
        for hook in measurements[label]["target_forwards"]:
            row = by_case[hook["case_id"]]
            if hook["input_tokens"] == 1:
                hook["input_ids_sha256"] = SCORER._ids_digest(
                    [row["generated_tokens"][0]]
                )
    result = SCORER.score_development(
        cases, measurements, selected_step=128, reuse=reuse
    )
    assert result["development_count_gates_passed"]
    assert result["metrics"]["baseline"]["512"]["wrong_source"]["exact_eos"] == 256
    assert result["metrics"]["baseline"]["90"]["sourcezero"]["exact_eos"] == 256

    measurements["baseline-sourcezero"]["sourcezero_pre_mapper"][0][
        "adapter_input_abs_max"
    ] = 0.01
    with pytest.raises(ValueError, match="physically zero"):
        SCORER.score_development(
            cases, measurements, selected_step=128, reuse=reuse
        )


def test_split_native_must_match_exact_tokens_and_termination():
    cases, measurements, reuse = matrix()
    measurements["reference-split_native"]["rows"][0]["generated_tokens"] = [9]
    first_case = cases[0]["id"]
    first_hooks = [
        hook for hook in measurements["reference-split_native"]["target_forwards"]
        if hook["case_id"] == first_case
    ]
    first_hooks[-1]["input_ids_sha256"] = SCORER._ids_digest([9])
    result = SCORER.score_development(
        cases, measurements, selected_step=128, reuse=reuse
    )
    assert not result["development_count_gates_passed"]
    assert not result["gates"][
        "split_native_exact_tokens_and_termination_all_256_each_bucket"
    ]
