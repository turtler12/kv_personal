"""Fixed-decision official NQ short-answer semantics for projected token spans.

Reference commit fb26a3073b1fe636c97302890a27b491d6530130, predicates in
upstream-eval_utils.py and upstream-nq_eval.py. Prediction byte offsets are -1,
so upstream equality reduces to exact non-null original token span-set equality.
Gold annotations are consumed only here, after no-gold projection has finished.
"""

import hashlib
import json

from projection import ProjectedAnswer


class ScoringError(ValueError):
    pass


def example_id(value):
    if type(value) is int:
        return str(value)
    if type(value) is not str:
        raise ScoringError("host example ID must be an exact decimal string or integer")
    try:
        valid = str(int(value)) == value
    except ValueError:
        valid = False
    if not valid:
        raise ScoringError("host example ID must be an exact decimal string or integer")
    return value


def _pair(span, start, end):
    left, right = span[start], span[end]
    if type(left) is not int or type(right) is not int:
        raise ScoringError("gold span coordinates must be integers")
    if (left, right) == (-1, -1):
        return None
    if not 0 <= left < right:
        raise ScoringError("invalid original gold span")
    return left, right


def _gold_annotation(annotation):
    if (
        type(annotation) is not dict
        or type(annotation.get("short_answers")) is not list
    ):
        raise ScoringError(
            "pass every original annotation with original short-span lists"
        )
    label = annotation.get("yes_no_answer")
    if type(label) is int and label in (-1, 0, 1):
        label = {-1: "none", 0: "no", 1: "yes"}[label]
    elif type(label) is str and label.lower() in ("none", "no", "yes"):
        label = label.lower()
    else:
        raise ScoringError("invalid original yes/no label")
    token_spans, nonnull = [], 0
    for span in annotation["short_answers"]:
        if type(span) is not dict:
            raise ScoringError("invalid original short span")
        try:
            tokens = _pair(span, "start_token", "end_token")
            byte_span = _pair(span, "start_byte", "end_byte")
        except KeyError as exc:
            raise ScoringError("missing original span coordinate") from exc
        if tokens is not None or byte_span is not None:
            nonnull += 1
            token_spans.append(tokens)  # None preserves non-null byte-only span.
    if label != "none" and nonnull:
        raise ScoringError("original YES/NO and spans cannot coexist")
    return label, token_spans, nonnull


def prediction_json(host_example_id, answer):
    if not isinstance(answer, ProjectedAnswer):
        raise ScoringError("prediction must come from the no-gold projection adapter")
    if answer.status not in ("answered", "abstained", "failed"):
        raise ScoringError("unknown projection status")
    spans = answer.token_spans
    if answer.yes_no_answer not in ("none", "yes", "no"):
        raise ScoringError("invalid projected yes/no label")
    if spans and answer.yes_no_answer != "none":
        raise ScoringError("projected YES/NO and spans cannot coexist")
    if any(
        type(s) is not tuple
        or len(s) != 2
        or any(type(v) is not int for v in s)
        or not 0 <= s[0] < s[1]
        for s in spans
    ):
        raise ScoringError("invalid projected original-token span")
    has_answer = bool(spans or answer.yes_no_answer != "none")
    if (answer.status == "answered") != has_answer:
        raise ScoringError("projection status and answer presence differ")
    return dict(
        example_id=example_id(host_example_id),
        long_answer=dict(start_token=-1, end_token=-1, start_byte=-1, end_byte=-1),
        long_answer_score=1.0,
        short_answers_score=1.0,
        short_answers=[
            dict(start_token=left, end_token=right, start_byte=-1, end_byte=-1)
            for left, right in spans
        ],
        yes_no_answer=answer.yes_no_answer.upper(),
    )


def score_case(host_example_id, projected_answer, all_original_annotations):
    """Never filter gold by prefix retention, chosen cohort, vote agreement or prediction."""
    prediction = prediction_json(host_example_id, projected_answer)
    if type(all_original_annotations) is not list or not all_original_annotations:
        raise ScoringError("all original annotations are required")
    labels = [_gold_annotation(a) for a in all_original_annotations]
    positive_votes = sum(
        bool(nonnull or label != "none") for label, _, nonnull in labels
    )
    extractive_votes = sum(bool(nonnull) for _, _, nonnull in labels)
    has_gold = positive_votes >= 2
    has_pred = bool(
        prediction["short_answers"] or projected_answer.yes_no_answer != "none"
    )
    correct = False
    if has_gold and has_pred:
        if projected_answer.yes_no_answer != "none":
            correct = any(
                label == projected_answer.yes_no_answer for label, _, _ in labels
            )
        else:
            predicted = set(projected_answer.token_spans)
            correct = any(set(spans) == predicted for _, spans, _ in labels)
    annotations_hash = hashlib.sha256(
        json.dumps(
            all_original_annotations,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    return dict(
        example_id=prediction["example_id"],
        gold_has_answer=has_gold,
        pred_has_answer=has_pred,
        is_correct=correct,
        score=1.0,
        projection_status=projected_answer.status,
        projection_failure=projected_answer.failure,
        projection_evidence=dict(
            display_prefix_sha256=projected_answer.display_prefix_sha256,
            sidecar_sha256=projected_answer.sidecar_sha256,
            raw_output_sha256=projected_answer.raw_output_sha256,
            termination_sha256=projected_answer.termination_sha256,
            requested_spans=projected_answer.requested_spans,
            duplicate_spans_removed=projected_answer.duplicate_spans_removed,
            matches=projected_answer.matches,
        ),
        original_annotation_count=len(labels),
        original_annotations_sha256=annotations_hash,
        gold_non_null_annotation_votes=positive_votes,
        extractive_annotation_votes=extractive_votes,
        official_prediction=prediction,
    )


def aggregate(scores, expected_example_ids, *, require_extractive_cohort=True):
    """All expected cases remain in the denominator; no confidence threshold search."""
    expected = [example_id(i) for i in expected_example_ids]
    observed = [example_id(row["example_id"]) for row in scores]
    if (
        not expected
        or len(set(expected)) != len(expected)
        or len(set(observed)) != len(observed)
        or set(expected) != set(observed)
    ):
        raise ScoringError(
            "one scored prediction, including failures, is required for every expected ID"
        )
    for row in scores:
        if row["score"] != 1.0 or type(row["score"]) is not float:
            raise ScoringError("fixed confidence must be numeric 1.0")
        if row["projection_status"] not in ("answered", "abstained", "failed"):
            raise ScoringError("unknown prediction status")
        if any(
            type(row[key]) is not bool
            for key in ("gold_has_answer", "pred_has_answer", "is_correct")
        ):
            raise ScoringError("invalid official case statistics")
        if require_extractive_cohort and (
            row["extractive_annotation_votes"] < 2 or not row["gold_has_answer"]
        ):
            raise ScoringError(
                "primary cohort requires at least two original extractive annotations per case"
            )
    correct = sum(r["is_correct"] for r in scores)
    gold = sum(r["gold_has_answer"] for r in scores)
    predicted = sum(r["pred_has_answer"] for r in scores)
    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    failed = sum(r["projection_status"] == "failed" for r in scores)
    abstained = sum(r["projection_status"] == "abstained" for r in scores)
    return dict(
        cases=len(scores),
        correct_cases=correct,
        gold_answerable_cases=gold,
        predicted_answer_cases=predicted,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_correct_case_fraction=correct / len(scores),
        recall_equals_case_accuracy=bool(gold == len(scores)),
        primary_extractive_cohort_enforced=require_extractive_cohort,
        failed_predictions=failed,
        explicit_abstentions=abstained,
        null_prediction_rate=(failed + abstained) / len(scores),
        failed_prediction_rate=failed / len(scores),
        abstention_rate=abstained / len(scores),
        fixed_confidence=1.0,
        threshold_optimized=False,
        document_assisted_postprocessing=True,
        latency_requires_all_arm_projection_cost=True,
    )
