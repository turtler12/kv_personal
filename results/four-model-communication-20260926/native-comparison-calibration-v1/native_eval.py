"""Native-only per-direction calibration measurement.

This helper owns no runtime construction, hooks, cleanup, model loading, or files.
It returns JSON-serializable evidence for a driver that owns those boundaries.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


SCHEMA = "native-comparison-calibration-direction/v1"
TEACHER_PURPOSE = "native-calibration:teacher"
GREEDY_PURPOSE = "native-calibration:greedy"
MAX_NEW_TOKENS = 8


class NativeEvaluationError(ValueError):
    """The native runtime or its evidence differs from the frozen contract."""


def _logits(output: Any) -> Any:
    return output.get("logits") if isinstance(output, Mapping) else getattr(output, "logits", None)


def _digest(campaign: Any, values: Any) -> str:
    value = campaign.digest(values)
    if not isinstance(value, str) or len(value) != 64:
        raise NativeEvaluationError("campaign digest changed")
    return value


def _trace_copy(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(not isinstance(row, Mapping) for row in value):
        raise NativeEvaluationError("forward trace changed")
    return [dict(row) for row in value]


def _validate_teacher_trace(
    trace: list[dict[str, Any]],
    *,
    input_ids: list[int],
    prefix_tokens: int,
    campaign: Any,
) -> None:
    if len(trace) != 1:
        raise NativeEvaluationError("teacher forcing must use exactly one native forward")
    row = trace[0]
    if (
        row.get("purpose") != TEACHER_PURPOSE
        or row.get("input_tokens") != len(input_ids)
        or row.get("input_ids_sha256") != _digest(campaign, [input_ids])
        or row.get("cache_present") is not False
        or row.get("cache_seq_length") != 0
        or row.get("prefix_tokens_forwarded") != prefix_tokens
        or row.get("used_native_prefix") is not True
        or row.get("generated_native_prefix") is not True
    ):
        raise NativeEvaluationError("teacher native-prefix trace changed")


def _validate_greedy_trace(
    trace: list[dict[str, Any]],
    *,
    rendered: Mapping[str, Any],
    tokens: list[int],
    terminated: bool,
    campaign: Any,
) -> None:
    if not trace or len(trace) > MAX_NEW_TOKENS:
        raise NativeEvaluationError("greedy forward count changed")
    expected_forwards = len(tokens) + 1 if terminated else len(tokens)
    if (
        len(trace) != expected_forwards
        or (not terminated and len(tokens) != MAX_NEW_TOKENS)
    ):
        raise NativeEvaluationError("greedy forward inventory changed")
    first = trace[0]
    initial_ids = list(rendered["prefix_ids"]) + list(rendered["suffix_ids"])
    if (
        first.get("purpose") != GREEDY_PURPOSE
        or first.get("input_tokens") != len(initial_ids)
        or first.get("input_ids_sha256") != _digest(campaign, [initial_ids])
        or first.get("cache_present") is not False
        or first.get("cache_seq_length") != 0
        or first.get("prefix_tokens_forwarded") != len(rendered["prefix_ids"])
        or first.get("used_native_prefix") is not True
        or first.get("generated_native_prefix") is not True
    ):
        raise NativeEvaluationError("greedy initial native-prefix trace changed")
    for index, row in enumerate(trace[1:]):
        if (
            index >= len(tokens)
            or row.get("purpose") != GREEDY_PURPOSE
            or row.get("input_tokens") != 1
            or row.get("input_ids_sha256") != _digest(campaign, [[tokens[index]]])
            or row.get("cache_present") is not True
            or isinstance(row.get("cache_seq_length"), bool)
            or not isinstance(row.get("cache_seq_length"), int)
            or row["cache_seq_length"] <= 0
            or row.get("prefix_tokens_forwarded") != 0
            or row.get("used_native_prefix") is not False
            or row.get("generated_native_prefix") is not False
        ):
            raise NativeEvaluationError("greedy cached-token trace changed")


def _top5(torch: Any, logits: Any) -> list[dict[str, Any]]:
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[-1] < 5:
        raise NativeEvaluationError("logits must be finite [1,tokens,vocab] with vocab >= 5")
    if not bool(torch.isfinite(logits).all()):
        raise NativeEvaluationError("native logits are nonfinite")
    scores, ids = torch.topk(logits.detach().float(), k=5, dim=-1)
    scores = scores.cpu()
    ids = ids.cpu()
    return [
        {
            "ids": [int(value) for value in token_ids],
            "scores": [float(value) for value in token_scores],
        }
        for token_ids, token_scores in zip(ids[0].tolist(), scores[0].tolist(), strict=True)
    ]


def _assert_finite_json(value: Any, path: str = "result") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise NativeEvaluationError(f"nonfinite JSON value at {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise NativeEvaluationError(f"non-string JSON key at {path}")
            _assert_finite_json(item, f"{path}.{key}")
        return
    raise NativeEvaluationError(f"non-JSON value at {path}: {type(value).__name__}")


def evaluate_direction(
    torch: Any,
    runtime: Any,
    campaign: Any,
    case: dict[str, Any],
    *,
    counterfactual: bool,
    execution_id: str,
) -> dict[str, Any]:
    """Measure one frozen native original or counterfactual direction."""

    if not execution_id or not isinstance(execution_id, str):
        raise NativeEvaluationError("execution_id must be a nonempty string")
    if getattr(runtime, "_native_prefix_length", None) != 0:
        raise NativeEvaluationError("native prefix state is not clear")
    if getattr(runtime, "_forward_purpose", None) is not None:
        raise NativeEvaluationError("forward purpose state is not clear")
    model = getattr(runtime, "model", None)
    if model is None or getattr(model, "training", True) is not False:
        raise NativeEvaluationError("native model must already be frozen in eval mode")
    if any(bool(parameter.requires_grad) for parameter in model.parameters()):
        raise NativeEvaluationError("native model parameters must remain frozen")

    rendered = runtime.render(case, counterfactual=counterfactual)
    if not isinstance(rendered, Mapping):
        raise NativeEvaluationError("runtime rendering changed")
    for key in ("prefix_ids", "suffix_ids"):
        if not isinstance(rendered.get(key), list) or not rendered[key]:
            raise NativeEvaluationError(f"rendered {key} changed")
    answer = case.get("counterfactual_answer") if counterfactual else case.get("answer")
    if not isinstance(answer, str) or not answer:
        raise NativeEvaluationError("direction answer changed")
    gold_ids = campaign.exact_answer_ids(runtime, rendered, answer)
    if (
        not isinstance(gold_ids, list)
        or len(gold_ids) < 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in gold_ids)
    ):
        raise NativeEvaluationError("exact answer IDs changed")

    teacher_inputs = list(rendered["prefix_ids"]) + list(rendered["suffix_ids"]) + gold_ids[:-1]
    runtime.trace.clear()
    runtime._native_prefix_length = len(rendered["prefix_ids"])
    runtime._forward_purpose = TEACHER_PURPOSE
    teacher_output = None
    teacher_logits = None
    try:
        with torch.no_grad():
            teacher_output = runtime.model(
                input_ids=runtime.ids(teacher_inputs),
                use_cache=False,
                logits_to_keep=len(gold_ids),
            )
            teacher_logits = _logits(teacher_output)
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    if teacher_logits is None or tuple(teacher_logits.shape[:2]) != (1, len(gold_ids)):
        raise NativeEvaluationError("teacher logits shape changed")
    teacher_trace = _trace_copy(runtime.trace)
    _validate_teacher_trace(
        teacher_trace,
        input_ids=teacher_inputs,
        prefix_tokens=len(rendered["prefix_ids"]),
        campaign=campaign,
    )
    labels = runtime.ids(gold_ids)
    nll = torch.nn.functional.cross_entropy(
        teacher_logits.float().reshape(-1, teacher_logits.shape[-1]), labels.flatten()
    )
    if not bool(torch.isfinite(nll)):
        raise NativeEvaluationError("teacher NLL is nonfinite")
    argmax_ids = [int(value) for value in teacher_logits.argmax(-1)[0].detach().cpu().tolist()]
    per_token_match = [actual == expected for actual, expected in zip(argmax_ids, gold_ids, strict=True)]
    teacher_top5 = _top5(torch, teacher_logits)

    runtime._forward_purpose = GREEDY_PURPOSE
    try:
        with torch.no_grad():
            generated = runtime.answer(rendered, mode="native", max_new_tokens=MAX_NEW_TOKENS)
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    if not isinstance(generated, Mapping):
        raise NativeEvaluationError("native answer result changed")
    tokens = generated.get("tokens")
    if (
        not isinstance(tokens, list)
        or len(tokens) > MAX_NEW_TOKENS
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in tokens)
        or not isinstance(generated.get("response"), str)
        or not isinstance(generated.get("terminated"), bool)
    ):
        raise NativeEvaluationError("native greedy answer fields changed")
    generation_trace = _trace_copy(generated.get("forward_trace"))
    _validate_greedy_trace(
        generation_trace,
        rendered=rendered,
        tokens=tokens,
        terminated=generated["terminated"],
        campaign=campaign,
    )
    first_logits = generated.get("first_logits")
    if first_logits is None or tuple(first_logits.shape[:2]) != (1, 1):
        raise NativeEvaluationError("native first-token logits changed")
    first_top5 = _top5(torch, first_logits)[0]
    forward_count = len(teacher_trace) + len(generation_trace)
    if forward_count > 9:
        raise NativeEvaluationError("native forward ceiling exceeded")

    teacher_exact_eos = all(per_token_match)
    greedy_exact_answer = tokens == gold_ids[:-1]
    exact_eos = teacher_exact_eos and greedy_exact_answer and generated["terminated"] is True
    result = {
        "schema": SCHEMA,
        "execution_id": execution_id,
        "variant": "counterfactual" if counterfactual else "original",
        "render_geometry": {
            "prefix_tokens": len(rendered["prefix_ids"]),
            "prefix_ids_sha256": _digest(campaign, rendered["prefix_ids"]),
            "suffix_tokens": len(rendered["suffix_ids"]),
            "suffix_ids_sha256": _digest(campaign, rendered["suffix_ids"]),
            "gold_tokens_including_eos": len(gold_ids),
            "gold_ids_sha256": _digest(campaign, gold_ids),
            "teacher_input_tokens": len(teacher_inputs),
            "teacher_input_ids_sha256": _digest(campaign, teacher_inputs),
        },
        "gold_ids": list(gold_ids),
        "teacher_argmax_ids": argmax_ids,
        "teacher_per_token_match": per_token_match,
        "teacher_nll": float(nll.detach().cpu()),
        "teacher_top5": teacher_top5,
        "teacher_top5_score_kind": "raw_logit",
        "teacher_forward_trace": teacher_trace,
        "generated_tokens": list(tokens),
        "generated_tokens_sha256": _digest(campaign, tokens),
        "decoded_response": generated["response"],
        "terminated": generated["terminated"],
        "first_token_top5": first_top5,
        "first_token_top5_score_kind": "raw_logit",
        "generation_forward_trace": generation_trace,
        "teacher_exact_eos": teacher_exact_eos,
        "greedy_exact_answer": greedy_exact_answer,
        "exact_eos": exact_eos,
        "forward_count": forward_count,
        "forward_ceiling": 9,
        "stop_token_limitation": (
            "ModelRuntime.answer omits the accepted stop token from generated_tokens; "
            "termination is recorded separately and exact_eos also requires teacher-forced EOS argmax."
        ),
        "adapter_used": False,
        "source_capture_used": False,
        "training_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    _assert_finite_json(result)
    del teacher_output, teacher_logits, labels, nll, first_logits, generated
    if runtime._native_prefix_length != 0 or runtime._forward_purpose is not None:
        raise NativeEvaluationError("native runtime state was not reset")
    return result


__all__ = ["NativeEvaluationError", "evaluate_direction"]
