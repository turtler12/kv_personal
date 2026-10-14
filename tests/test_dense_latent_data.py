from __future__ import annotations

import json
import signal
import threading
from types import SimpleNamespace

import pytest

import dense_latent_replication.data as data_module
import dense_latent_replication.prepare_data as prep
from dense_latent_replication.data import (
    canonicalize_arc_question,
    extract_final_answer,
    normalize_question,
    render_openhermes,
    score_answer,
    stable_row_id,
)
from dense_latent_replication.prepare_data import (
    _add_combined_phase2,
    _canonicalize_rows,
    _deduplicate,
    _load_jsonl_tree,
    _write_jsonl,
    canonicalize_benchmark_row,
    deterministic_dev_split,
    prepare_ood_evaluation,
    prepare_openhermes,
    resolve_artifact_path,
)


def test_stable_ids_are_deterministic_and_revision_sensitive() -> None:
    first = stable_row_id("gsm8k", "openai/gsm8k", "abc", "train", 7)
    assert first == stable_row_id("gsm8k", "openai/gsm8k", "abc", "train", 7)
    assert first != stable_row_id("gsm8k", "openai/gsm8k", "def", "train", 7)


def test_arc_numeric_labels_become_canonical_letters() -> None:
    question, answer = canonicalize_arc_question({
        "question": "Which one?",
        "choices": {"label": ["1", "2", "3"], "text": ["x", "y", "z"]},
        "answerKey": "2",
    })
    assert question == "Which one?\nA. x\nB. y\nC. z"
    assert answer == "B"
    reordered_question, reordered_answer = canonicalize_arc_question({
        "question": "Reordered?",
        "choices": {"label": ["3", "1", "2"], "text": ["z", "x", "y"]},
        "answerKey": "1",
    })
    assert reordered_question == "Reordered?\nA. x\nB. y\nC. z"
    assert reordered_answer == "A"


def test_openbookqa_schema_uses_question_stem_and_records_provenance() -> None:
    row = canonicalize_benchmark_row(
        "openbookqa",
        {
            "id": "7-980",
            "question_stem": "The sun is responsible for",
            "choices": {"label": ["A", "B"], "text": ["rain", "plant growth"]},
            "answerKey": "B",
        },
        revision="deadbeef",
        split="test",
        index=0,
    )
    assert row["question"].startswith("The sun is responsible for\nA. rain")
    assert row["gold_answer"] == "B"
    assert row["source_id"] == "7-980"
    assert len(row["source_row_sha256"]) == 64


def test_mmlu_redux_schema_preserves_primary_and_secondary_labels() -> None:
    row = canonicalize_benchmark_row(
        "mmlu_redux",
        {
            "question": "Which statement is true?",
            "choices": ["one", "two", "three", "four"],
            "answer": 3,
            "error_type": "wrong_groundtruth",
            "correct_answer": "2",
            "potential_reason": "annotation correction",
            "source": "https://example.test/source",
        },
        revision="deadbeef",
        split="test",
        index=7,
        source_config="abstract_algebra",
    )
    assert row["question"].endswith("A. one\nB. two\nC. three\nD. four")
    assert row["gold_answer"] == "C"
    assert row["source_id"] == "abstract_algebra:7"
    assert row["source_config"] == "abstract_algebra"
    assert row["benchmark_labels"]["error_type"] == "wrong_groundtruth"
    assert row["benchmark_labels"]["suggested_correct_answer"] == "2"
    assert row["benchmark_labels"]["suggested_correct_answer_label"] == "C"
    assert row["benchmark_labels"]["original_gold_answer"] == "D"
    assert row["benchmark_labels"]["primary_gold_source"] == "redux_suggested_correction"
    assert row["benchmark_labels"]["single_choice_scorable"] is True

    unscorable = canonicalize_benchmark_row(
        "mmlu_redux",
        {
            "question": "Impossible choice?",
            "choices": ["one", "two", "three", "four"],
            "answer": 1,
            "error_type": "no_correct_answer",
            "correct_answer": "a value outside the listed choices",
            "potential_reason": "missing option",
            "source": None,
        },
        revision="deadbeef",
        split="test",
        index=8,
        source_config="abstract_algebra",
    )
    assert unscorable["benchmark_labels"]["original_gold_answer"] == "B"
    assert unscorable["benchmark_labels"]["single_choice_scorable"] is False


def test_medqa_schema_canonicalizes_four_options() -> None:
    row = canonicalize_benchmark_row(
        "medqa",
        {
            "id": "test-00001",
            "sent1": "Most likely diagnosis?",
            "sent2": "",
            "ending0": "alpha",
            "ending1": "beta",
            "ending2": "gamma",
            "ending3": "delta",
            "label": 1,
        },
        revision="deadbeef",
        split="test",
        index=1,
    )
    assert row["question"] == (
        "Most likely diagnosis?\nA. alpha\nB. beta\nC. gamma\nD. delta"
    )
    assert row["gold_answer"] == "B"
    assert row["task"] == "medqa"


def test_ood_loader_uses_only_full_pinned_test_configs(monkeypatch) -> None:
    mmlu = {
        "question": "Question?",
        "choices": ["a", "b", "c", "d"],
        "answer": 0,
        "error_type": "ok",
        "correct_answer": None,
        "potential_reason": None,
        "source": None,
    }
    medqa = {
        "id": "test-00000",
        "sent1": "Diagnosis?",
        "sent2": "",
        "ending0": "a",
        "ending1": "b",
        "ending2": "c",
        "ending3": "d",
        "label": 3,
    }
    calls = []

    def fake_load(name, split, revision, *, config=None):
        calls.append((name, split, revision, config))
        return [mmlu if name == "mmlu_redux" else medqa]

    monkeypatch.setattr(prep, "MMLU_REDUX_EXPECTED_CONFIGS", 1)
    monkeypatch.setattr(prep, "MMLU_REDUX_EXPECTED_ROWS", 1)
    monkeypatch.setattr(prep, "MEDQA_EXPECTED_ROWS", 1)
    monkeypatch.setattr(prep, "source_configs", lambda name, revision: ["subject"])
    monkeypatch.setattr(prep, "load_source", fake_load)
    groups = prepare_ood_evaluation({"mmlu_redux": "mmlu-sha", "medqa": "medqa-sha"})
    assert [name for name, _ in groups] == ["eval/mmlu_redux", "eval/medqa"]
    assert all(row["source_split"] == "test" for _, rows in groups for row in rows)
    assert calls == [
        ("mmlu_redux", "test", "mmlu-sha", "subject"),
        ("medqa", "test", "medqa-sha", None),
    ]


def test_score_answer_never_finds_gold_inside_reasoning() -> None:
    row = {"gold_answer": "42"}
    assert not score_answer("We considered 42, but changed our mind.\nAnswer: 5", row)
    assert not score_answer("The tempting result was 42, but that was wrong.", row)
    assert score_answer("Reasoning mentioned 5.\nAnswer: 42", row)
    assert score_answer("Work: 5 + 5.\n\\boxed{42}", row)
    assert score_answer("Long derivation\n42", row)
    assert score_answer(r"Work. \boxed{\frac{84}{2}}", {"gold_answer": r"\frac{84}{2}"})
    assert score_answer(r"The largest value is $\boxed 2$.", {"gold_answer": "2"})
    assert score_answer(r"Answer: \boxed{42}", {"gold_answer": "42"})
    assert score_answer("Answer: 0.5", {"gold_answer": r"\frac{1}{2}"})
    assert score_answer("Answer: 1/2", {"gold_answer": r"\dfrac{1}{2}"})
    assert score_answer("Answer: 42", {"gold_answer": r"\frac{84}{2}"})
    assert not score_answer("Answer: 1/3", {"gold_answer": r"\frac{1}{2}"})


def test_restricted_symbolic_scoring_handles_radicals_without_unsafe_parsing() -> None:
    assert score_answer(r"Answer: 2^{1/2}", {"gold_answer": r"\sqrt{2}"})
    assert score_answer(
        r"Answer: 1/\sqrt{2}", {"gold_answer": r"\frac{\sqrt{2}}{2}"}
    )
    assert score_answer(r"Answer: \pi/2", {"gold_answer": r"\frac{\pi}{2}"})
    assert not score_answer(r"Answer: \sqrt{3}", {"gold_answer": r"\sqrt{2}"})
    assert not score_answer("Answer: x + 1", {"gold_answer": "y + 1"})
    assert not score_answer(
        "Answer: a", {"task": "math500", "gold_answer": "A"}
    )
    assert score_answer(
        "Answer: b", {"task": "arc_challenge", "gold_answer": "B"}
    )
    assert not score_answer(
        "Answer: __import__('os').system('false')", {"gold_answer": "0"}
    )
    assert not score_answer("Answer: the result is probably two", {"gold_answer": "2"})


@pytest.mark.skipif(
    not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread(),
    reason="POSIX main-thread alarm behavior required",
)
def test_symbolic_scoring_restores_existing_alarm_handler() -> None:
    previous = signal.getsignal(signal.SIGALRM)

    def existing_handler(signum, frame):
        del signum, frame

    signal.signal(signal.SIGALRM, existing_handler)
    try:
        assert score_answer(r"Answer: \sqrt{2}", {"gold_answer": "2^(1/2)"})
        assert signal.getsignal(signal.SIGALRM) is existing_handler
    finally:
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.skipif(
    not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread(),
    reason="POSIX main-thread alarm behavior required",
)
def test_symbolic_construction_of_both_sides_runs_under_alarm(monkeypatch) -> None:
    observed_timers = []

    def observed_parser(value, sympy):
        observed_timers.append(signal.getitimer(signal.ITIMER_REAL)[0])
        return sympy.Integer(value)

    monkeypatch.setattr(data_module, "_restricted_symbolic", observed_parser)
    assert data_module._symbolically_equal("2", "2")
    assert len(observed_timers) == 2
    assert all(0 < remaining <= 0.25 for remaining in observed_timers)


def test_answer_extraction_is_fail_closed_for_prose_and_uses_last_marker() -> None:
    assert extract_final_answer("Answer: A\nCorrection\nAnswer: B") == "B"
    assert extract_final_answer("The answer might be 17 in this sentence.") is None


def test_markdown_final_answer_declarations_match_teacher_formats() -> None:
    assert score_answer("**Answer: 5**", {"task": "gsm8k", "gold_answer": "5"})
    assert score_answer("**Answer: 0**", {"task": "gsm8k", "gold_answer": "0"})
    assert score_answer(
        "**Final Answer: 17**", {"task": "gsm8k", "gold_answer": "17"}
    )
    assert score_answer(
        "### Final Answer:\nB. east",
        {"task": "arc_challenge", "gold_answer": "B"},
    )
    assert score_answer(
        "### Final Answer:\n\n**B.east**",
        {"task": "openbookqa", "gold_answer": "B"},
    )


def test_markdown_declarations_do_not_search_reasoning_for_gold() -> None:
    row = {"task": "gsm8k", "gold_answer": "312"}
    assert not score_answer(
        "An earlier calculation produced 312, but it was mistaken.\n**Answer: 624**",
        row,
    )
    assert not score_answer(
        "### Final Answer:\nThe reasoning mentioned 312 but concludes 624.",
        row,
    )
    assert not score_answer(
        "Reasoning only: perhaps 312, perhaps 624.",
        row,
    )


def test_dev_split_is_disjoint_complete_and_order_stable() -> None:
    rows = [{"id": f"row-{index}"} for index in range(20)]
    train, dev = deterministic_dev_split(rows, 4, seed=11, task="gsm8k")
    train_again, dev_again = deterministic_dev_split(list(reversed(rows)), 4, seed=11,
                                                     task="gsm8k")
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in dev)
    assert len(train) + len(dev) == len(rows)
    assert {row["id"] for row in dev} == {row["id"] for row in dev_again}
    assert {row["id"] for row in train} == {row["id"] for row in train_again}


def test_cross_split_deduplication_preserves_evaluation_row() -> None:
    kept, exclusions = _deduplicate([
        ("eval/gsm8k", [{"id": "eval", "question": "Same question"}]),
        ("phase2_train/gsm8k", [{"id": "train", "question": " same  QUESTION "}]),
    ])
    assert kept["eval/gsm8k"][0]["id"] == "eval"
    assert "phase2_train/gsm8k" not in kept
    assert exclusions == [{
        "reason": "normalized_exact_question_duplicate",
        "group": "phase2_train/gsm8k",
        "id": "train",
        "kept_group": "eval/gsm8k",
        "kept_id": "eval",
    }]


def test_ood_eval_duplicate_is_retained_while_training_copy_is_removed() -> None:
    kept, exclusions = _deduplicate([
        ("eval/mmlu_redux", [{"id": "mmlu", "question": "Shared question"}]),
        ("eval/medqa", [{"id": "medqa", "question": "shared QUESTION"}]),
        ("phase2_train/gsm8k", [{"id": "train", "question": " Shared question "}]),
    ])
    assert [row["id"] for row in kept["eval/mmlu_redux"]] == ["mmlu"]
    assert [row["id"] for row in kept["eval/medqa"]] == ["medqa"]
    assert "phase2_train/gsm8k" not in kept
    assert {item["reason"] for item in exclusions} == {
        "normalized_exact_question_duplicate_retained_eval",
        "normalized_exact_question_duplicate",
    }


def test_phase2_combined_contract_has_deterministic_task_order() -> None:
    groups = {
        "phase2_train/arc_challenge": [{"id": "arc-train"}],
        "phase2_train/gsm8k": [{"id": "gsm-train"}],
        "phase2_train/math_algebra": [{"id": "math-train"}],
        "phase2_dev/arc_challenge": [{"id": "arc-dev"}],
        "phase2_dev/gsm8k": [{"id": "gsm-dev"}],
        "phase2_dev/math_algebra": [{"id": "math-dev"}],
    }
    _add_combined_phase2(groups)
    assert [row["id"] for row in groups["phase2/train"]] == [
        "gsm-train", "math-train", "arc-train"
    ]
    assert [row["id"] for row in groups["phase2/dev"]] == [
        "gsm-dev", "math-dev", "arc-dev"
    ]


def test_invalid_training_rows_are_logged_but_invalid_eval_is_fatal() -> None:
    invalid = [{"problem": "No declared answer", "solution": "The work ends here."}]
    rows, exclusions = _canonicalize_rows(
        "math_algebra",
        invalid,
        revision="deadbeef",
        split="train",
        exclude_invalid=True,
    )
    assert rows == []
    assert exclusions[0]["reason"] == "invalid_canonical_training_row"
    assert exclusions[0]["source_id"] == "0"
    assert len(exclusions[0]["source_row_sha256"]) == 64

    with pytest.raises(ValueError, match="invalid official evaluation row"):
        _canonicalize_rows(
            "math500",
            invalid,
            revision="deadbeef",
            split="test",
            exclude_invalid=False,
        )


def test_openhermes_is_shuffled_disjoint_and_filters_benchmark_substrings() -> None:
    rows = [
        {"id": str(index), "conversations": [
            {"from": "human", "value": f"Prompt number {index}"},
            {"from": "gpt", "value": f"Response number {index}"},
        ]}
        for index in range(12)
    ]
    rows.append({"id": "leak", "conversations": [
        {"from": "human", "value": "Please solve What is 2 + 2? now"},
        {"from": "gpt", "value": "Four"},
    ]})
    benchmark = {"eval/gsm8k": [{"question": "What is 2 + 2?"}]}
    train, dev, exclusions = prepare_openhermes(
        rows, revision="rev", benchmark_rows=benchmark, train_count=7,
        dev_count=3, seed=4, mode="conversation",
    )
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in dev)
    assert len(train) == 7 and len(dev) == 3
    assert all("What is 2 + 2?" not in row["text"] for row in train + dev)
    assert any(item["reason"] == "benchmark_question_substring" for item in exclusions)


def test_openhermes_reused_source_id_gets_unique_index_bound_ids() -> None:
    rows = [
        {"id": "reused", "conversations": [
            {"from": "human", "value": "First distinct prompt"},
            {"from": "gpt", "value": "First answer"},
        ]},
        {"id": "reused", "conversations": [
            {"from": "human", "value": "Second distinct prompt"},
            {"from": "gpt", "value": "Second answer"},
        ]},
    ]
    train, dev, exclusions = prepare_openhermes(
        rows,
        revision="rev",
        benchmark_rows={},
        train_count=2,
        dev_count=0,
        seed=0,
        mode="conversation",
    )
    assert dev == [] and exclusions == []
    assert {row["source_id"] for row in train} == {"reused"}
    assert {row["source_index"] for row in train} == {0, 1}
    assert len({row["id"] for row in train}) == 2


def test_openhermes_duplicate_text_is_rejected_before_train_dev_split() -> None:
    def row(source_id, prompt):
        return {"id": source_id, "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": "Shared answer"},
        ]}

    rows = [
        row("duplicate-a", "Repeated prompt"),
        row("duplicate-b", "  repeated   PROMPT "),
        row("unique-a", "Unique prompt one"),
        row("unique-b", "Unique prompt two"),
    ]
    train, dev, exclusions = prepare_openhermes(
        rows,
        revision="rev",
        benchmark_rows={},
        train_count=2,
        dev_count=1,
        seed=7,
        mode="conversation",
    )
    selected = train + dev
    assert len(selected) == 3
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in dev)
    assert len({row["normalized_text_sha256"] for row in selected}) == 3
    duplicate_exclusions = [
        item for item in exclusions if item["reason"] == "duplicate_rendered_text"
    ]
    assert len(duplicate_exclusions) == 1
    assert duplicate_exclusions[0]["kept_source_index"] in {0, 1}


def test_ood_questions_are_in_openhermes_decontamination_index() -> None:
    rows = [
        {"id": "leak", "conversations": [
            {"from": "human", "value": "Most likely diagnosis?"},
            {"from": "gpt", "value": "Beta"},
        ]},
        {"id": "clean", "conversations": [
            {"from": "human", "value": "Unrelated instruction"},
            {"from": "gpt", "value": "Done"},
        ]},
    ]
    benchmark = {
        "eval/medqa": [{"question": "Most likely diagnosis?\nA. alpha\nB. beta"}]
    }
    train, dev, exclusions = prepare_openhermes(
        rows,
        revision="rev",
        benchmark_rows=benchmark,
        train_count=1,
        dev_count=0,
        seed=0,
        mode="conversation",
    )
    assert [row["source_id"] for row in train] == ["clean"]
    assert dev == []
    assert any(item["reason"] == "benchmark_question_substring" for item in exclusions)


def test_include_ood_defaults_on_with_explicit_opt_out(tmp_path) -> None:
    default = prep.parse_args(["--output-dir", str(tmp_path / "default")])
    without = prep.parse_args(
        ["--output-dir", str(tmp_path / "without"), "--no-include-ood"]
    )
    with_ood = prep.parse_args(
        ["--output-dir", str(tmp_path / "with"), "--include-ood"]
    )
    assert default.include_ood is True
    assert without.include_ood is False
    assert with_ood.include_ood is True


def test_openhermes_render_mode_is_explicit() -> None:
    conversation = [
        {"from": "system", "value": "Be useful."},
        {"from": "human", "value": "Question"},
        {"from": "gpt", "value": "Answer"},
    ]
    assert "Answer" in render_openhermes(conversation, "conversation")
    assert "Question" in render_openhermes(conversation, "instruction")
    assert "Answer" not in render_openhermes(conversation, "instruction")
    with pytest.raises(ValueError):
        render_openhermes(conversation, "implicit")


def test_normalized_question_only_folds_case_and_whitespace() -> None:
    assert normalize_question("  What\nIS  this? ") == "what is this?"


def test_run_writes_hashed_manifest_and_refuses_overwrite(tmp_path, monkeypatch) -> None:
    revisions = {name: f"sha-{name}" for name in prep.SOURCES}
    benchmark = {
        "eval/gsm8k": [{
            "id": "eval-1", "task": "gsm8k", "question": "Q?",
            "gold_answer": "1", "source_repo": "repo", "source_revision": "sha",
            "source_split": "test",
        }],
        "phase2/train": [{"id": "train-contract", "question": "train"}],
        "phase2/dev": [{"id": "dev-contract", "question": "dev"}],
    }
    monkeypatch.setattr(prep, "resolve_revisions", lambda names: {
        name: revisions[name] for name in names
    })
    monkeypatch.setattr(prep, "prepare_benchmarks", lambda *args, **kwargs: (benchmark, []))
    monkeypatch.setattr(prep, "load_source", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        prep,
        "prepare_openhermes",
        lambda *args, **kwargs: (
            [{"id": "oh-train", "text": "train"}],
            [{"id": "oh-dev", "text": "dev"}],
            [],
        ),
    )
    output = tmp_path / "prepared"
    args = SimpleNamespace(
        output_dir=output, phase="all", benchmark_dir=None,
        openhermes_train_count=1, openhermes_dev_count=1,
        benchmark_dev_count=1, openhermes_mode="conversation", seed=42,
        include_ood=False,
    )
    manifest_path = prep.run(args)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["sources"]["gsm8k"]["revision"] == "sha-gsm8k"
    assert {artifact["rows"] for artifact in manifest["artifacts"]} == {0, 1}
    assert all(len(artifact["sha256"]) == 64 for artifact in manifest["artifacts"])
    assert all(not prep.Path(artifact["path"]).is_absolute() for artifact in manifest["artifacts"])
    assert (output / "phase2/train.jsonl").is_file()
    assert (output / "phase2/dev.jsonl").is_file()
    assert resolve_artifact_path(output, "phase2/train.jsonl") == output / "phase2/train.jsonl"
    legacy_absolute = output / "phase2/dev.jsonl"
    assert resolve_artifact_path(output, legacy_absolute) == legacy_absolute
    with pytest.raises(FileExistsError):
        prep.run(args)


def test_jsonl_loader_preserves_unicode_line_separator_inside_string(tmp_path) -> None:
    path = tmp_path / "eval" / "unicode.jsonl"
    question = "First clause\u2028second clause"
    _write_jsonl(path, [{"id": "unicode", "question": question}])
    loaded = _load_jsonl_tree(tmp_path)
    assert loaded["eval/unicode"] == [{"id": "unicode", "question": question}]
