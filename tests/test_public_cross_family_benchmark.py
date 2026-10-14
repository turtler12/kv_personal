from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "public_cross_family_benchmark",
    Path(__file__).parents[1] / "research/public_cross_family_benchmark.py",
)
assert SPEC and SPEC.loader
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class Tokenizer:
    def __init__(self, multiplier=1):
        self.multiplier = multiplier

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text] * self.multiplier

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False
    ):
        return "".join(
            f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in messages
        ) + ("<assistant>\n" if add_generation_prompt else "")


def row(task, index=0, context="The supplied document describes a green widget."):
    result = {"_id": str(index), "context": context}
    if task == "longbench_v2":
        result.update(
            question="QUESTION_SENTINEL?",
            answer="B",
            choice_A="red",
            choice_B="green",
            choice_C="blue",
            choice_D="yellow",
        )
    else:
        result.update(
            input="QUESTION_SENTINEL?", answers=["REFERENCE_SENTINEL", "green widget"]
        )
    return result


def streams(count=3):
    return {task: [row(task, i) for i in range(count)] for task in benchmark.TASKS}


def test_render_excludes_question_and_references_from_transfer_prefix():
    for task in benchmark.TASKS:
        case = benchmark.render_case(task, row(task), Tokenizer())
        assert "QUESTION_SENTINEL" not in case["prefix"]
        assert (
            "REFERENCE_SENTINEL" not in case["prefix"] + case["suffix"] + case["empty"]
        )
        assert "QUESTION_SENTINEL" in case["suffix"]
        assert "supplied document" not in case["empty"]
        assert "supplied document" in case["prefix"]
        assert case["prefix"].endswith("I will use this document.\n</assistant>\n")
        benchmark.validate_boundary(case, Tokenizer())


def test_selection_is_order_independent_and_reference_independent():
    original = streams(5)
    selected, audit = benchmark.select_cases(
        original, Tokenizer(), Tokenizer(), limit=2
    )
    changed = {task: list(reversed(rows)) for task, rows in original.items()}
    for task in benchmark.TASKS[:2]:
        for item in changed[task]:
            item["answers"] = ["entirely different reference"]
    repeated, _ = benchmark.select_cases(changed, Tokenizer(), Tokenizer(), limit=2)
    assert [c["id"] for c in selected] == [c["id"] for c in repeated]
    assert len(selected) == 6 and len(audit) == 15
    assert sum(a["selected"] for a in audit) == 6
    assert all(c["case_sha256"] for c in selected)


def test_admission_rejects_source_overflow_without_document_truncation():
    inputs = streams(1)
    inputs["hotpotqa"].append(row("hotpotqa", 99, "x" * 5000))
    selected, audit = benchmark.select_cases(inputs, Tokenizer(2), Tokenizer())
    rejected = next(a for a in audit if a.get("id") == "hotpotqa:99")
    assert rejected["tokens"]["target_full"] + 32 < 8192
    assert rejected["tokens"]["source_full"] + 32 > 8192
    assert not rejected["eligible"]
    assert "hotpotqa:99" not in {c["id"] for c in selected}
    assert all(
        "supplied document describes a green widget." in c["prefix"] for c in selected
    )


def test_budget_includes_generation_and_v2_is_explicit_extrapolation():
    inputs = streams(1)
    # Determine exact prompt overhead; the prefix itself would fit.
    base = benchmark.render_case("qasper", row("qasper", 99, "x"), Tokenizer())
    overhead = len(base["prefix"] + base["suffix"]) - 1
    inputs["qasper"].append(row("qasper", 99, "x" * (8192 - overhead - 127)))
    cases, audit = benchmark.select_cases(inputs, Tokenizer(), Tokenizer())
    rejected = next(a for a in audit if a.get("id") == "qasper:99")
    assert rejected["tokens"]["target_full"] == 8192 - 127
    assert not rejected["eligible"]
    assert (
        next(c for c in cases if c["dataset"] == "longbench_v2")["context_policy"]
        == "context-length-extrapolation"
    )


def test_boundary_mechanics_fail_closed():
    class MergingTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [text]

    with pytest.raises(ValueError, match="token-ID boundary"):
        benchmark.validate_boundary({"prefix": "a", "suffix": "b"}, MergingTokenizer())


def test_scores_use_max_reference_f1_and_strict_v2_parser():
    case = benchmark.render_case("qasper", row("qasper"), Tokenizer())
    assert benchmark.score(case, "The green widget.") == 1
    assert benchmark.score(case, "green") == pytest.approx(2 / 3)
    assert benchmark.score(case, "red") == 0
    case = benchmark.render_case("longbench_v2", row("longbench_v2"), Tokenizer())
    assert benchmark.score(case, "Answer: B") == 1
    assert benchmark.score(case, "C") == 0


def test_no_overwrite_or_resume(tmp_path):
    path = tmp_path / "artifact.json"
    benchmark.write_new_json(path, {"original": True})
    with pytest.raises(FileExistsError):
        benchmark.write_new_json(path, {"original": False})
    assert json.loads(path.read_text()) == {"original": True}
    assert benchmark.arm_order(0) == ("native", "mapped", "no_context")
    assert benchmark.arm_order(1) == ("no_context", "mapped", "native")


def test_report_keeps_failed_and_missing_cases_in_denominator():
    cases, _ = benchmark.select_cases(streams(2), Tokenizer(), Tokenizer(), limit=2)
    case = next(c for c in cases if c["dataset"] == "qasper")
    good = {
        "case": case["id"],
        "case_sha256": case["case_sha256"],
        "arm": "native",
        "status": "ok",
        "answer": "green widget",
        "total_first_logit_ms": 10,
        "generation_cap_reached": True,
    }
    error = dict(good, arm="mapped", status="error")
    report = benchmark.summarize(cases, [good, error])
    assert not report["complete"]
    arms = report["by_dataset"]["qasper"]["arms"]
    assert arms["native"]["score_percent"] == 50
    assert arms["native"]["generation_caps"] == 1
    assert arms["mapped"]["errors"] == 1
    assert arms["mapped"]["missing"] == 1
    assert arms["mapped"]["score_percent"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        benchmark.summarize(cases, [good, good])


def test_case_selection_rejects_invalid_rows_without_silent_omission():
    inputs = streams(1)
    inputs["hotpotqa"].append(row("hotpotqa", 44, ""))
    _, audit = benchmark.select_cases(inputs, Tokenizer(), Tokenizer())
    assert len(audit) == 4
    assert any(a["reason"] == "invalid-row: empty or invalid document" for a in audit)


def frozen_manifest(tmp_path):
    cases, admissions = benchmark.select_cases(streams(1), Tokenizer(), Tokenizer())
    benchmark.qa.write_jsonl(tmp_path / "cases.jsonl", cases)
    benchmark.qa.write_jsonl(tmp_path / "admissions.jsonl", admissions)
    manifest = {
        "schema": benchmark.SCHEMA,
        "models": benchmark.MODELS,
        "data": benchmark.DATA,
        "checkpoint_sha256": benchmark.CHECKPOINT_SHA,
        "control_kl_threshold_nats": benchmark.CONTROL_KL_THRESHOLD,
        "counts": {task: 1 for task in benchmark.TASKS},
        "cases_sha256": benchmark.file_sha(tmp_path / "cases.jsonl"),
        "admissions_sha256": benchmark.file_sha(tmp_path / "admissions.jsonl"),
    }
    path = tmp_path / "manifest.json"
    benchmark.write_new_json(path, manifest)
    return path


def test_frozen_admission_and_case_bytes_are_verified(tmp_path):
    path = frozen_manifest(tmp_path)
    _, cases = benchmark.load_frozen(path)
    assert len(cases) == 3
    with (tmp_path / "admissions.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="admissions.jsonl hash mismatch"):
        benchmark.load_frozen(path)


def test_run_refuses_existing_output_before_loading_models(tmp_path):
    path = frozen_manifest(tmp_path)
    output = tmp_path / "existing-run"
    output.mkdir()
    with pytest.raises(FileExistsError, match="refusing to resume or overwrite"):
        benchmark.run(SimpleNamespace(manifest=path, output=output))


def test_model_paths_bind_repository_and_revision(tmp_path):
    for role, identity in benchmark.MODELS.items():
        path = (
            tmp_path
            / ("models--" + identity["repo"].replace("/", "--"))
            / "snapshots"
            / identity["revision"]
        )
        path.mkdir(parents=True)
        benchmark.validate_snapshot_path(path, role)
        with pytest.raises(ValueError, match="pinned Hugging Face"):
            benchmark.validate_snapshot_path(path.with_name("wrong-revision"), role)
        with pytest.raises(ValueError, match="pinned Hugging Face"):
            benchmark.validate_snapshot_path(
                tmp_path / "models--wrong--repo" / "snapshots" / identity["revision"],
                role,
            )


def test_predeclared_control_gate_rejects_nonfinite_and_gross_difference():
    assert benchmark.control_passes(0.01, finite_logits=True, cache_lengths_equal=True)
    assert not benchmark.control_passes(
        0.0101, finite_logits=True, cache_lengths_equal=True
    )
    assert not benchmark.control_passes(
        float("nan"), finite_logits=True, cache_lengths_equal=True
    )
    assert not benchmark.control_passes(
        0.0, finite_logits=False, cache_lengths_equal=True
    )
    assert not benchmark.control_passes(
        0.0, finite_logits=True, cache_lengths_equal=False
    )


def test_parallel_admission_exactly_matches_sequential_including_errors():
    class VariableTokenizer(Tokenizer):
        def encode(self, text, add_special_tokens=False):
            if "SLOW_ROW" in text:
                time.sleep(0.003)
            if "ENCODE_ERROR" in text:
                raise ValueError("intentional tokenization error")
            return super().encode(text, add_special_tokens)

    inputs = streams(5)
    for task in benchmark.TASKS:
        inputs[task][0]["context"] += " SLOW_ROW"
        inputs[task].extend(
            [
                row(task, 40, ""),
                row(task, 41, "ENCODE_ERROR"),
                row(task, 41),  # Failed admission still consumes the first public ID.
                row(task, 42, "x" * 33000),
                row(task, 0),
            ]
        )
    sequential = benchmark.select_cases(
        inputs, VariableTokenizer(), Tokenizer(), workers=1
    )
    parallel = benchmark.select_cases(
        inputs, VariableTokenizer(), Tokenizer(), workers=4
    )
    assert sequential == parallel
    assert benchmark.qa.canonical_json(sequential) == benchmark.qa.canonical_json(
        parallel
    )
    for task in benchmark.TASKS:
        audits = [audit for audit in parallel[1] if audit["dataset"] == task]
        assert [audit["source_index"] for audit in audits] == list(range(10))
        assert audits[6]["reason"] == "invalid-row: intentional tokenization error"
        assert audits[7]["reason"] == "invalid-row: duplicate public ID"
        assert "id" not in audits[7] and "tokens" not in audits[7]


@pytest.mark.parametrize("workers", [0, -1, 33])
def test_admission_worker_count_is_bounded(workers):
    with pytest.raises(ValueError, match="workers must be between"):
        benchmark.select_cases(streams(1), Tokenizer(), Tokenizer(), workers=workers)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A", "A"),
        (" (B) ", "B"),
        ("C.", "C"),
        ("[D]!", "D"),
        ("Answer: C", "C"),
        ("The correct answer is (B).", "B"),
        ("According to the text", None),
        ("Based on the passage", None),
        ("There is a green widget", None),
        ("A or B", None),
        ("Answer: A or B", None),
        ("Answer: A. Answer: B", None),
        ("(A", None),
        ("A)", None),
        ("", None),
    ],
)
def test_strict_multiple_choice_parser(text, expected):
    assert benchmark.parse_mcq_answer(text) == expected


def test_v2_report_counts_invalid_answers_as_wrong():
    cases, _ = benchmark.select_cases(streams(2), Tokenizer(), Tokenizer())
    selected = [case for case in cases if case["dataset"] == "longbench_v2"]
    rows = [
        {
            "case": case["id"],
            "case_sha256": case["case_sha256"],
            "arm": "native",
            "status": "ok",
            "answer": answer,
            "total_first_logit_ms": 10,
        }
        for case, answer in zip(selected, ["Based on the passage", "Answer: B"])
    ]
    report = benchmark.summarize(cases, rows)
    native = report["by_dataset"]["longbench_v2"]["arms"]["native"]
    assert native["invalid_answers"] == 1
    assert native["score_percent"] == 50
    assert benchmark.score(selected[0], "Based on the passage") == 0
