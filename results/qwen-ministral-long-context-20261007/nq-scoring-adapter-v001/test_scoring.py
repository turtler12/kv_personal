"""Offline strict projection and independent pinned-official predicate equivalence."""

import ast
import collections
import copy
import hashlib
import inspect
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from projection import ProjectedAnswer, RawModelOutput, SidecarError, project_prediction
from fixed_decision import ScoringError, aggregate, prediction_json, score_case

HERE = Path(__file__).parent


def raw(value, *, reason="stop", token_ids=(5, 2), eos_token_ids=(2,)):
    return RawModelOutput(
        json.dumps(value, ensure_ascii=False) if type(value) is dict else value,
        reason,
        token_ids,
        eos_token_ids,
    )


def spans(*entries):
    return dict(kind="spans", spans=[dict(quote=q, occurrence=o) for q, o in entries])


def project(value, prefix="one two one", sidecar=None, **kw):
    sidecar = [[0, 3], [4, 7], [8, 11]] if sidecar is None else sidecar
    return project_prediction(prefix, sidecar, raw(value, **kw))


def gold_span(left, right):
    return dict(
        start_token=left, end_token=right, start_byte=left * 10, end_byte=right * 10
    )


def annotation(*bounds, label=-1):
    return dict(
        id="77",
        short_answers=[gold_span(*b) for b in bounds],
        yes_no_answer=label,
        long_answer=dict(start_token=0, end_token=99, start_byte=0, end_byte=999),
    )


def test_repeated_exact_occurrence_and_host_large_id_insertion():
    answer = project(spans(("one", 1)))
    assert answer.token_spans == ((2, 3),)
    assert answer.matches[0]["boundary_aligned_matches"] == 2
    payload = prediction_json("18446744073709551699", answer)
    assert payload["example_id"] == "18446744073709551699"
    assert payload["short_answers"] == [
        dict(start_token=2, end_token=3, start_byte=-1, end_byte=-1)
    ]
    assert set(payload["long_answer"].values()) == {-1}
    assert payload["short_answers_score"] == 1.0


def test_overlapping_matches_and_span_sets_preserved_without_merging():
    answer = project(spans(("a a", 1), ("a a", 0)), "a a a", [[0, 1], [2, 3], [4, 5]])
    assert answer.token_spans == ((0, 2), (1, 3))
    assert all(m["boundary_aligned_matches"] == 2 for m in answer.matches)
    assert answer.requested_spans == 2


def test_only_exact_boundary_aligned_matches_count_as_occurrences():
    answer = project(spans(("one", 0)), "someone one", [[0, 7], [8, 11]])
    assert answer.token_spans == ((1, 2),)
    assert answer.matches[0]["boundary_aligned_matches"] == 1
    assert (
        project(spans(("one", 1)), "someone one", [[0, 7], [8, 11]]).status == "failed"
    )


def test_multispan_html_gaps_map_to_original_half_open_tokens():
    prefix = "alpha beta gamma"
    mapping = [None, [0, 5], None, None, [6, 10], [11, 16], None]
    answer = project(spans(("alpha beta", 0), ("gamma", 0)), prefix, mapping)
    assert answer.token_spans == ((1, 5), (5, 6))
    assert (
        score_case("1", answer, [annotation((1, 5), (5, 6))] * 2)["is_correct"] is True
    )


def test_exact_duplicate_entries_deduplicate_but_do_not_add_annotation_votes():
    answer = project(spans(("one", 1), ("one", 0), ("one", 1)))
    assert answer.token_spans == ((0, 1), (2, 3))
    assert answer.duplicate_spans_removed == 1
    assert answer.requested_spans == 3
    score = score_case("1", answer, [annotation((2, 3), (0, 1), (2, 3))])
    assert score["gold_non_null_annotation_votes"] == 1
    assert score["gold_has_answer"] is False
    assert score["is_correct"] is False


def test_unicode_quotes_are_exact_without_normalization_case_or_fuzzy_repair():
    prefix = "Café Cafe\u0301 Ω Ω 😀"
    pieces = prefix.split(" ")
    sidecar, offset = [], 0
    for piece in pieces:
        sidecar.append([offset, offset + len(piece)])
        offset += len(piece) + 1
    assert project(spans(("Cafe\u0301", 0)), prefix, sidecar).token_spans == ((1, 2),)
    assert project(spans(("Ω", 0)), prefix, sidecar).token_spans == ((2, 3),)
    assert project(spans(("😀", 0)), prefix, sidecar).token_spans == ((4, 5),)
    for quote in ("café", "CAFÉ", "Cafe", "Ω Ω ", "afé"):
        assert project(spans((quote, 0)), prefix, sidecar).status == "failed"


@pytest.mark.parametrize(
    "value",
    [
        '{"kind":"spans","spans":[',
        '```json\n{"kind":"abstain"}\n```',
        '{"kind":"abstain"} trailing',
        '{"kind":"abstain"}{"kind":"abstain"}',
        '{"kind":"abstain","kind":"yes_no"}',
        '{"kind":"spans","spans":[{"quote":"one","quote":"two","occurrence":0}]}',
        '{"kind":"spans","spans":[{"quote":"one","occurrence":NaN}]}',
        '{"kind":"spans","spans":[{"quote":"\\ud800","occurrence":0}]}',
        [],
        None,
        5,
        {"kind": "span", "spans": []},
        {"kind": "spans", "spans": []},
        {"kind": "spans", "spans": [{"quote": "one", "occurrence": 0, "extra": 1}]},
        {"kind": "spans", "spans": [{"quote": "one"}]},
        {"kind": "spans", "spans": [{"quote": 5, "occurrence": 0}]},
        {"kind": "spans", "spans": [{"quote": "", "occurrence": 0}]},
        spans(("one", True)),
        spans(("one", 0.0)),
        spans(("one", -1)),
        spans(("one", 2)),
        {
            "kind": "spans",
            "spans": [{"quote": "one", "occurrence": 0}],
            "answer": "YES",
        },
        {"kind": "yes_no", "answer": "yes"},
        {"kind": "yes_no", "answer": "MAYBE"},
        {"kind": "yes_no", "answer": "YES", "spans": []},
        {"kind": "abstain", "spans": []},
        {"kind": "abstain", "example_id": "1"},
    ],
)
def test_invalid_model_outputs_become_explicit_failed_null_predictions(value):
    answer = project(value)
    assert answer.status == "failed"
    assert answer.token_spans == () and answer.yes_no_answer == "none"
    assert answer.failure
    score = score_case("1", answer, [annotation((0, 1))] * 2)
    result = aggregate([score], ["1"])
    assert result["cases"] == 1 and result["recall"] == 0
    assert result["failed_predictions"] == 1


def test_one_invalid_member_invalidates_whole_span_set_without_partial_credit():
    answer = project(spans(("one", 0), ("missing", 0)))
    assert answer.status == "failed" and answer.token_spans == ()
    valid_but_incomplete = project(spans(("one", 0)))
    assert (
        valid_but_incomplete.status == "answered"
    )  # Cannot infer missing gold during projection.
    score = score_case("1", valid_but_incomplete, [annotation((0, 1), (2, 3))] * 2)
    assert score["pred_has_answer"] is True and score["is_correct"] is False


@pytest.mark.parametrize("reason", ["length", "error", "unknown"])
def test_even_complete_json_fails_if_generation_did_not_reach_verified_stop(reason):
    answer = project(spans(("one", 0)), reason=reason)
    assert answer.status == "failed"
    assert answer.raw_output_sha256 and answer.termination_sha256


@pytest.mark.parametrize(
    "tokens,eos",
    [
        ((), (2,)),
        ((5,), (2,)),
        ((2, 5, 2), (2,)),
        ((True, 2), (2,)),
        ((5, 2), ()),
        ((5, 2), (True,)),
    ],
)
def test_real_eos_token_evidence_required(tokens, eos):
    assert (
        project(spans(("one", 0)), token_ids=tokens, eos_token_ids=eos).status
        == "failed"
    )


def test_plain_text_without_termination_receipt_is_not_silently_accepted():
    answer = project_prediction("one", [[0, 3]], '{"kind":"abstain"}')
    assert answer.status == "failed"
    assert "termination evidence" in answer.failure


@pytest.mark.parametrize(
    "prefix,sidecar",
    [
        ("a b", [[0, 1], [2, 4]]),
        ("a b", [[0, 1], [1, 3]]),
        ("a b", [[0, 1]]),
        ("a b", [[2, 3]]),
        ("a  b", [[0, 1], [3, 4]]),
        ("a\tb", [[0, 1], [2, 3]]),
        ("a", [[False, 1]]),
        ("a", [[0, 0]]),
        ("a", {"0": [0, 1]}),
        ("", []),
    ],
)
def test_malformed_or_untrimmed_host_sidecars_raise_infrastructure_errors(
    prefix, sidecar
):
    with pytest.raises(SidecarError):
        project_prediction(prefix, sidecar, raw({"kind": "abstain"}))


def test_projection_signature_cannot_receive_gold_and_cannot_search_removed_suffix():
    assert list(inspect.signature(project_prediction).parameters) == [
        "retained_display_prefix",
        "retained_token_to_character",
        "raw_model_output",
    ]
    assert project(spans(("removed", 0)), "one", [[0, 3]]).status == "failed"
    with pytest.raises(TypeError):
        project_prediction(
            "one", [[0, 3]], raw(spans(("one", 0))), gold=[annotation((0, 1))]
        )


def test_yes_no_and_explicit_abstain_are_distinct_valid_states():
    for label, integer in (("YES", 1), ("NO", 0)):
        answer = project(dict(kind="yes_no", answer=label))
        assert answer.status == "answered" and not answer.token_spans
        score = score_case("1", answer, [annotation(label=integer)] * 2)
        assert score["is_correct"] is True
    abstain = project(dict(kind="abstain"))
    assert abstain.status == "abstained" and abstain.failure is None


def test_original_gold_alternatives_order_duplicates_overlap_and_hash_preserved():
    answer = project(spans(("one", 1)))
    original = [
        annotation((0, 1)),
        annotation((0, 1)),
        annotation((2, 3), (2, 3)),
        annotation(),
    ]
    untouched = copy.deepcopy(original)
    score = score_case("2", answer, original)
    assert (
        score["is_correct"] is True
    )  # Exact match to ONE original alternative is enough.
    assert score["original_annotation_count"] == 4
    assert score["gold_non_null_annotation_votes"] == 3
    assert original == untouched
    changed = copy.deepcopy(original)
    changed.pop()
    assert (
        score_case("2", answer, changed)["original_annotations_sha256"]
        != score["original_annotations_sha256"]
    )


def test_all_expected_cases_stay_in_denominator_and_precision_is_fixed_decision():
    gold = [annotation((0, 1))] * 2
    answers = [
        project(spans(("one", 0))),
        project(spans(("two", 0))),
        project(dict(kind="abstain")),
        project("truncated{"),
    ]
    scores = [score_case(str(i), p, gold) for i, p in enumerate(answers)]
    result = aggregate(scores, list(map(str, range(4))))
    assert result["recall"] == result["exact_correct_case_fraction"] == 0.25
    assert result["precision"] == 0.5
    assert result["f1"] == pytest.approx(1 / 3)
    assert result["null_prediction_rate"] == 0.5
    assert result["abstention_rate"] == result["failed_prediction_rate"] == 0.25
    assert result["threshold_optimized"] is False
    with pytest.raises(ScoringError):
        aggregate(scores[:-1], list(map(str, range(4))))
    with pytest.raises(ScoringError):
        aggregate(scores + [scores[0]], list(map(str, range(4))))
    with pytest.raises(ScoringError):
        aggregate(scores, ["0", "0", "1", "2", "3"])
    scores[0]["score"] = 0.9
    with pytest.raises(ScoringError):
        aggregate(scores, list(map(str, range(4))))


def test_primary_cohort_does_not_silently_admit_yes_no_or_one_extractive_vote():
    answer = project(dict(kind="yes_no", answer="YES"))
    score = score_case("1", answer, [annotation(label=1)] * 2)
    with pytest.raises(ScoringError):
        aggregate([score], ["1"])
    assert aggregate([score], ["1"], require_extractive_cohort=False)["recall"] == 1


def official_oracle():
    """Execute the exact pinned pure predicates, avoiding unrelated CLI/dependencies."""
    protocol = json.loads((HERE / "protocol.json").read_text())
    for name, expected in protocol["reference_sha256"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected
    names = {
        "NQLabel",
        "Span",
        "is_null_span_list",
        "nonnull_span_equal",
        "span_set_equal",
        "gold_has_short_answer",
    }
    tree = ast.parse((HERE / "upstream-eval_utils.py").read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        and n.name in names
        or isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)
    ]
    util = {
        "collections": collections,
        "FLAGS": SimpleNamespace(short_non_null_threshold=2),
    }
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "pinned-eval-utils", "exec"),
        util,
    )
    tree = ast.parse((HERE / "upstream-nq_eval.py").read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"safe_divide", "score_short_answer", "compute_f1"}
    ]
    evaluator = {
        "util": SimpleNamespace(**util),
        "OrderedDict": collections.OrderedDict,
    }
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "pinned-nq-eval", "exec"),
        evaluator,
    )
    return SimpleNamespace(**util), SimpleNamespace(**evaluator)


def reference_labels(util, annotations):
    def span(record):
        return util.Span(
            record["start_byte"],
            record["end_byte"],
            record["start_token"],
            record["end_token"],
        )

    return [
        util.NQLabel(
            "1",
            util.Span(-1, -1, -1, -1),
            [span(s) for s in a["short_answers"]],
            {-1: "none", 0: "no", 1: "yes"}[a["yes_no_answer"]],
            0,
            0,
        )
        for a in annotations
    ]


def reference_prediction(util, answer):
    return util.NQLabel(
        "1",
        util.Span(-1, -1, -1, -1),
        [util.Span(-1, -1, *s) for s in answer.token_spans],
        answer.yes_no_answer,
        1.0,
        1.0,
    )


def test_exact_pinned_reference_equivalence_8880_adversarial_cases():
    util, evaluator = official_oracle()
    variants = [
        annotation(),
        annotation((0, 1)),
        annotation((1, 2)),
        annotation((0, 1), (0, 1)),
        annotation((0, 1), (1, 2)),
        annotation((0, 2), (1, 3)),
        annotation(label=1),
        annotation(label=0),
        dict(
            annotation(),
            short_answers=[
                dict(start_token=-1, end_token=-1, start_byte=-1, end_byte=-1)
            ],
        ),
        dict(
            annotation(),
            short_answers=[
                dict(start_token=-1, end_token=-1, start_byte=0, end_byte=3)
            ],
        ),
    ]
    predictions = [
        ProjectedAnswer(status="abstained"),
        ProjectedAnswer(status="failed", failure="fixture"),
        ProjectedAnswer(status="answered", yes_no_answer="yes"),
        ProjectedAnswer(status="answered", yes_no_answer="no"),
        ProjectedAnswer(status="answered", token_spans=((0, 1),)),
        ProjectedAnswer(status="answered", token_spans=((1, 2),)),
        ProjectedAnswer(status="answered", token_spans=((1, 2), (0, 1), (0, 1))),
        ProjectedAnswer(status="answered", token_spans=((0, 2), (1, 3))),
    ]
    stats = []
    seen = 0
    for size in (1, 2, 3):
        for values in itertools.product(variants, repeat=size):
            originals = list(values)
            untouched = copy.deepcopy(originals)
            labels = reference_labels(util, originals)
            for answer in predictions:
                actual = score_case("1", answer, originals)
                expected = evaluator.score_short_answer(
                    labels, reference_prediction(util, answer)
                )
                assert (
                    tuple(
                        actual[k]
                        for k in (
                            "gold_has_answer",
                            "pred_has_answer",
                            "is_correct",
                            "score",
                        )
                    )
                    == expected
                )
                stats.append(expected)
                seen += 1
            assert originals == untouched
    assert seen == 8880
    official = evaluator.compute_f1(stats)
    scored = []
    for i, (g, p, c, s) in enumerate(stats):
        scored.append(
            dict(
                example_id=str(i),
                gold_has_answer=g,
                pred_has_answer=p,
                is_correct=c,
                score=s,
                projection_status="answered" if p else "abstained",
                extractive_annotation_votes=0,
            )
        )
    result = aggregate(
        scored, list(map(str, range(seen))), require_extractive_cohort=False
    )
    assert all(result[k] == official[k] for k in ("precision", "recall", "f1"))


def test_frozen_prompt_is_byte_identical_to_current_metadata_audit():
    protocol = json.loads((HERE / "protocol.json").read_text())
    for name, expected in protocol["implementation_sha256"].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected
    source = HERE.parent / "nq-prefix-eligibility-v003/audit_full_documents.py"
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == protocol["prompt_source_sha256"]
    )
    tree = ast.parse(source.read_text())
    prompt = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "PROMPT" for t in n.targets)
    )
    assert (HERE / "prompt.txt").read_text() == prompt
    assert hashlib.sha256(prompt.encode()).hexdigest() == protocol["prompt_sha256"]
    assert protocol["prompt_changed"] is False


def test_projection_receipt_binds_target_prefix_sidecar_raw_output_and_stop():
    sidecar = [None, [0, 3], None]
    untouched = copy.deepcopy(sidecar)
    answer = project(spans(("one", 0)), "one", sidecar)
    assert sidecar == untouched
    score = score_case("1", answer, [annotation((1, 2))] * 2)
    evidence = score["projection_evidence"]
    assert evidence["display_prefix_sha256"] == hashlib.sha256(b"one").hexdigest()
    assert (
        evidence["sidecar_sha256"]
        == hashlib.sha256(
            json.dumps(sidecar, separators=(",", ":")).encode()
        ).hexdigest()
    )
    assert evidence["raw_output_sha256"] and evidence["termination_sha256"]
    assert evidence["matches"][0]["original_token_span"] == [1, 2]
