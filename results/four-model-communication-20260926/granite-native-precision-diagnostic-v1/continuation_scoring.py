"""Pure scoring and trace validation for 64-token continuation studies."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any


SCORED_TOKENS = 64
REQUIRED_CACHED_ARMS = (
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
)


class ContinuationScoringError(ValueError):
    """Raised when continuation evidence is malformed or internally inconsistent."""


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _token_ids(value: Sequence[Any], *, name: str, count: int | None = None) -> list[int]:
    if isinstance(value, (str, bytes)):
        raise ContinuationScoringError(f"{name} must be a token-ID sequence")
    result = list(value)
    if count is not None and len(result) != count:
        raise ContinuationScoringError(f"{name} must contain exactly {count} tokens")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in result):
        raise ContinuationScoringError(f"{name} must contain nonnegative integer token IDs")
    return result


def validate_target_ids(
    continuation_ids: Sequence[Any], target_ids: Sequence[Any]
) -> dict[str, Any]:
    """Bind 65 continuation IDs to their 64 teacher-forced labels."""

    continuation = _token_ids(
        continuation_ids, name="continuation_ids", count=SCORED_TOKENS + 1
    )
    targets = _token_ids(target_ids, name="target_ids", count=SCORED_TOKENS)
    if continuation[1:] != targets:
        raise ContinuationScoringError(
            "target_ids must equal continuation_ids[1:] exactly"
        )
    return {
        "continuation_ids_sha256": _digest([continuation]),
        "target_ids_sha256": _digest([targets]),
        "consumed_input_ids": continuation[:-1],
        "target_ids": targets,
        "scored_tokens": SCORED_TOKENS,
    }


def _validate_logits(native_logits: Any, arm_logits: Any, target_ids: list[int], torch: Any) -> None:
    expected_prefix = (1, SCORED_TOKENS)
    if (
        getattr(native_logits, "ndim", None) != 3
        or getattr(arm_logits, "ndim", None) != 3
        or tuple(native_logits.shape[:2]) != expected_prefix
        or tuple(arm_logits.shape[:2]) != expected_prefix
        or tuple(native_logits.shape) != tuple(arm_logits.shape)
    ):
        raise ContinuationScoringError(
            "native and arm logits must have matching [1,64,vocab] shapes"
        )
    if native_logits.shape[-1] < 2:
        raise ContinuationScoringError("logit vocabulary must contain at least two tokens")
    if not native_logits.is_floating_point() or not arm_logits.is_floating_point():
        raise ContinuationScoringError("logits must use floating dtypes")
    if native_logits.device != arm_logits.device:
        raise ContinuationScoringError("native and arm logits must share one device")
    if max(target_ids) >= native_logits.shape[-1]:
        raise ContinuationScoringError("target token ID exceeds the logit vocabulary")
    if not bool(torch.isfinite(native_logits).all()) or not bool(
        torch.isfinite(arm_logits).all()
    ):
        raise ContinuationScoringError("logits must all be finite")


def score_logits(
    native_logits: Any,
    arm_logits: Any,
    target_ids: Sequence[Any],
    torch: Any,
) -> dict[str, Any]:
    """Compute 64-token NLL and full-vocabulary KL(P_native || P_arm).

    Both metrics reuse the supplied logits; this function performs no model forward.
    """

    targets = _token_ids(target_ids, name="target_ids", count=SCORED_TOKENS)
    _validate_logits(native_logits, arm_logits, targets, torch)
    labels = torch.tensor(targets, dtype=torch.long, device=native_logits.device).reshape(1, -1)
    with torch.no_grad():
        native = native_logits.detach().float()
        arm = arm_logits.detach().float()
        native_nll_tensor = torch.nn.functional.cross_entropy(
            native.reshape(-1, native.shape[-1]), labels.reshape(-1)
        )
        arm_nll_tensor = torch.nn.functional.cross_entropy(
            arm.reshape(-1, arm.shape[-1]), labels.reshape(-1)
        )
        native_log_prob = torch.nn.functional.log_softmax(native, dim=-1)
        arm_log_prob = torch.nn.functional.log_softmax(arm, dim=-1)
        native_prob = native_log_prob.exp()
        kl_tensor = torch.nn.functional.kl_div(
            arm_log_prob, native_prob, reduction="batchmean"
        ) / SCORED_TOKENS
    values = {
        "native_nll": float(native_nll_tensor.item()),
        "arm_nll": float(arm_nll_tensor.item()),
        "nll_delta": float((arm_nll_tensor - native_nll_tensor).item()),
        "kl_native_to_arm": float(kl_tensor.item()),
    }
    if any(not math.isfinite(value) for value in values.values()):
        raise ContinuationScoringError("computed continuation metrics must be finite")
    return {
        **values,
        "scored_tokens": SCORED_TOKENS,
        "vocab_size": int(native_logits.shape[-1]),
        "target_ids_sha256": _digest([targets]),
    }


def score_arm_set(
    native_logits: Any,
    arm_logits: Mapping[str, Any],
    target_ids: Sequence[Any],
    torch: Any,
) -> dict[str, dict[str, Any]]:
    """Score the exact prospective cached-arm inventory against one native forward."""

    required: set[str] = set(REQUIRED_CACHED_ARMS)
    observed: set[str] = set(arm_logits)
    if observed != required:
        missing = sorted(required - observed)
        extra = sorted(observed - required)
        raise ContinuationScoringError(
            f"cached arm inventory differs: missing={missing}, extra={extra}"
        )
    return {
        arm: score_logits(native_logits, arm_logits[arm], target_ids, torch)
        for arm in REQUIRED_CACHED_ARMS
    }


def _trace_row(trace: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if isinstance(trace, (str, bytes)) or len(trace) != 1:
        raise ContinuationScoringError("continuation scoring must use exactly one forward")
    row = trace[0]
    if not isinstance(row, Mapping):
        raise ContinuationScoringError("forward trace row must be an object")
    return row


def _check_common_trace(
    row: Mapping[str, Any], *, model_id: str | None, purpose: str | None
) -> None:
    if model_id is not None and row.get("model_id") != model_id:
        raise ContinuationScoringError("forward trace used the wrong receiver model")
    if purpose is not None and row.get("purpose") != purpose:
        raise ContinuationScoringError("forward trace used the wrong purpose")


def validate_prefill(
    trace: Sequence[Mapping[str, Any]],
    prefix_ids: Sequence[Any],
    *,
    model_id: str | None = None,
    purpose: str | None = None,
) -> dict[str, Any]:
    """Validate the source/native prefix-only forward that creates a cache."""

    prefix = _token_ids(prefix_ids, name="prefix_ids")
    if not prefix:
        raise ContinuationScoringError("prefix_ids must not be empty")
    row = _trace_row(trace)
    _check_common_trace(row, model_id=model_id, purpose=purpose)
    if (
        row.get("input_tokens") != len(prefix)
        or row.get("input_ids_sha256") != _digest([prefix])
        or row.get("cache_present") is not False
        or row.get("cache_seq_length") != 0
        or row.get("prefix_tokens_forwarded") != len(prefix)
        or row.get("used_native_prefix") is not True
        or row.get("generated_native_prefix") is not True
    ):
        raise ContinuationScoringError("prefix prefill trace changed")
    return {
        "input_tokens": len(prefix),
        "consumed_input_ids": prefix,
        "input_ids_sha256": _digest([prefix]),
        "resulting_cache_tokens": len(prefix),
    }


def validate_execution(
    trace: Sequence[Mapping[str, Any]],
    prefix_tokens: int,
    continuation_ids: Sequence[Any],
    *,
    execution_kind: str,
    prefix_ids: Sequence[Any] | None = None,
    model_id: str | None = None,
    purpose: str | None = None,
) -> dict[str, Any]:
    """Validate native-full or suffix-only cached continuation execution.

    ``execution_kind`` is ``native_full`` or ``cached_suffix``. All mapped,
    physical-zero, shuffled-source, frozen-mapper, and native-cache parity arms
    use ``cached_suffix``.
    """

    if isinstance(prefix_tokens, bool) or not isinstance(prefix_tokens, int) or prefix_tokens <= 0:
        raise ContinuationScoringError("prefix_tokens must be a positive integer")
    continuation = _token_ids(
        continuation_ids, name="continuation_ids", count=SCORED_TOKENS + 1
    )
    suffix_inputs = continuation[:-1]
    row = _trace_row(trace)
    _check_common_trace(row, model_id=model_id, purpose=purpose)

    if execution_kind == "native_full":
        if prefix_ids is None:
            raise ContinuationScoringError("native_full validation requires prefix_ids")
        prefix = _token_ids(prefix_ids, name="prefix_ids", count=prefix_tokens)
        consumed = prefix + suffix_inputs
        expected = {
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": prefix_tokens,
            "used_native_prefix": True,
            "generated_native_prefix": True,
        }
    elif execution_kind == "cached_suffix":
        consumed = suffix_inputs
        expected = {
            "cache_present": True,
            "cache_seq_length": prefix_tokens,
            "prefix_tokens_forwarded": 0,
            "used_native_prefix": False,
            "generated_native_prefix": False,
        }
    else:
        raise ContinuationScoringError(
            "execution_kind must be 'native_full' or 'cached_suffix'"
        )

    if row.get("input_tokens") != len(consumed):
        raise ContinuationScoringError("forward trace consumed the wrong token count")
    if row.get("input_ids_sha256") != _digest([consumed]):
        raise ContinuationScoringError("forward trace consumed different token IDs")
    if any(row.get(key) != value for key, value in expected.items()):
        raise ContinuationScoringError("forward trace has invalid prefix/cache geometry")
    return {
        "execution_kind": execution_kind,
        "prefix_tokens": prefix_tokens,
        "cache_tokens_consumed": int(row["cache_seq_length"]),
        "input_tokens": len(consumed),
        "consumed_input_ids": consumed,
        "input_ids_sha256": _digest([consumed]),
        "target_ids": continuation[1:],
        "target_ids_sha256": _digest([continuation[1:]]),
        "scored_tokens": SCORED_TOKENS,
    }
