"""Held-out quality metrics for the real Qwen3 KV-transfer proof of concept.

The functions in this module are intentionally NumPy-first and model agnostic.
Integration code can pass NumPy arrays, Python sequences, or torch tensors. Torch
is never imported at module import time, which keeps the default TrustRouter test
environment free of heavy research dependencies.
"""

# Pyright's NumPy 2 overloads expose partially unknown implementation shapes even
# when public array boundaries are runtime-checked and converted to float64.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
VariantName: TypeAlias = Literal["oracle", "reinjection", "direct", "mapped"]
Statistic: TypeAlias = Callable[[FloatArray], float]
ArrayInput: TypeAlias = object


class NextTokenMetrics(TypedDict):
    """Bundle of next-token metrics against the target oracle."""

    kl_from_oracle: float
    top1_agreement: float
    topk_overlap: dict[int, float]


class RolloutFidelityMetrics(TypedDict):
    """Exact rollout fidelity versus an oracle token rollout."""

    prompts: int
    continuation_tokens: int
    per_rollout_common_prefix: list[int]
    mean_common_prefix: float
    token_agreement: float
    exact_match_rate: float


class NGramLoopDiagnostics(TypedDict):
    """Repeated n-gram and loop diagnostics relative to oracle continuations."""

    n: int
    candidate_repeated_ngram_rate: float
    oracle_repeated_ngram_rate: float
    excess_repeated_ngram_rate: float
    candidate_loop_rate: float
    oracle_loop_rate: float
    excess_loop_rate: float


class OracleForcedCheckpointMetrics(TypedDict):
    """Oracle-forced multistep fidelity summary at one horizon checkpoint."""

    checkpoint: int
    steps_evaluated: int
    mean_kl_from_oracle: float
    mean_top1_agreement: float
    per_step_kl_from_oracle: list[float]
    per_step_top1_agreement: list[float]


class OracleForcedFidelitySummary(TypedDict):
    """Oracle-forced fidelity summaries keyed by requested horizon."""

    checkpoints: dict[int, OracleForcedCheckpointMetrics]
    per_step_kl_from_oracle: list[float]
    per_step_top1_agreement: list[float]


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Percentile bootstrap confidence interval for a scalar statistic."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    n_resamples: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TaskRetention:
    """Raw and chance-floor-normalized retention for one task score.

    Scores are assumed to be higher-is-better accuracies or normalized task
    scores. ``floor_normalized_retention`` is computed as
    ``(candidate - chance_floor) / (oracle - chance_floor)`` and is only
    aggregated when the oracle is meaningfully above the floor.
    """

    task: str
    oracle_score: float
    candidate_score: float
    chance_floor: float
    raw_retention: float
    floor_normalized_retention: float
    oracle_meaningfully_above_floor: bool

    def to_dict(self) -> dict[str, float | bool | str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RolloutCollapseMetrics:
    """Greedy-rollout collapse summary for a transfer variant."""

    prompts: int
    continuation_tokens: int
    collapsed_prompts: int
    collapse_rate: float
    mean_tokens_before_collapse: float | None = None
    repetition_rate: float | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.prompts < 0 or self.continuation_tokens < 0 or self.collapsed_prompts < 0:
            raise ValueError("rollout counts must be non-negative")
        if self.collapsed_prompts > self.prompts:
            raise ValueError("collapsed_prompts cannot exceed prompts")
        _require_probability(self.collapse_rate, "collapse_rate")
        if self.prompts and not math.isclose(
            self.collapse_rate,
            self.collapsed_prompts / self.prompts,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("collapse_rate must equal collapsed_prompts / prompts")
        if self.repetition_rate is not None:
            _require_probability(self.repetition_rate, "repetition_rate")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RolloutQualityMetrics:
    """Rollout quality split into exact fidelity and degeneration diagnostics.

    This schema supersedes the older collapse-only view while keeping
    ``RolloutCollapseMetrics`` available for existing artifact readers.
    Degeneration is measured relative to the oracle rollout, so repetitive but
    oracle-faithful continuations are not mislabeled as collapse.
    """

    fidelity: RolloutFidelityMetrics
    ngram_diagnostics: Mapping[int, NGramLoopDiagnostics] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VariantEvaluation:
    """Quality schema for one held-out evaluation path.

    ``oracle`` is target full prefill. ``reinjection`` is target cache saved and
    reinserted through the adapter. ``direct`` is raw source-cache injection.
    ``mapped`` is learned source-to-target KV transfer plus the boundary token.
    """

    name: VariantName
    prefix_nll: float | None = None
    prefix_perplexity: float | None = None
    next_token_kl_from_oracle: float | None = None
    next_token_top1_agreement: float | None = None
    next_token_topk_overlap: Mapping[int, float] = field(default_factory=dict)
    attention_output_cosine: float | None = None
    per_layer_attention_output_cosine: tuple[float, ...] = ()
    task_scores: Mapping[str, float] = field(default_factory=dict)
    rollout_collapse: RolloutCollapseMetrics | None = None
    rollout_quality: RolloutQualityMetrics | None = None
    oracle_forced_fidelity: OracleForcedFidelitySummary | None = None
    metric_cis: Mapping[str, ConfidenceInterval] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.prefix_nll is not None:
            _require_finite(self.prefix_nll, "prefix_nll")
        if self.prefix_perplexity is not None:
            _require_nonnegative_finite(self.prefix_perplexity, "prefix_perplexity")
        if self.next_token_kl_from_oracle is not None:
            _require_nonnegative_finite(self.next_token_kl_from_oracle, "next_token_kl_from_oracle")
        if self.next_token_top1_agreement is not None:
            _require_probability(self.next_token_top1_agreement, "next_token_top1_agreement")
        for key, value in self.next_token_topk_overlap.items():
            if key <= 0:
                raise ValueError("top-k overlap keys must be positive")
            _require_probability(value, f"top-{key} overlap")
        if self.attention_output_cosine is not None:
            _require_cosine(self.attention_output_cosine, "attention_output_cosine")
        for index, value in enumerate(self.per_layer_attention_output_cosine):
            _require_cosine(value, f"per_layer_attention_output_cosine[{index}]")
        for task, value in self.task_scores.items():
            _require_finite(value, f"task_scores[{task!r}]")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Complete held-out quality result for the four required transfer paths."""

    oracle: VariantEvaluation
    reinjection: VariantEvaluation
    direct: VariantEvaluation
    mapped: VariantEvaluation
    mapped_task_retentions: Mapping[str, TaskRetention] = field(default_factory=dict)
    mean_raw_task_retention: float | None = None
    mean_floor_normalized_task_retention: float | None = None
    rollout_collapse_summary: Mapping[str, RolloutCollapseMetrics] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected: tuple[VariantName, ...] = ("oracle", "reinjection", "direct", "mapped")
        observed = (self.oracle.name, self.reinjection.name, self.direct.name, self.mapped.name)
        if observed != expected:
            raise ValueError(f"variant order must be {expected}, got {observed}")
        if self.mean_raw_task_retention is not None:
            _require_finite(self.mean_raw_task_retention, "mean_raw_task_retention")
        if self.mean_floor_normalized_task_retention is not None:
            _require_finite(
                self.mean_floor_normalized_task_retention,
                "mean_floor_normalized_task_retention",
            )

    @property
    def variants(self) -> Mapping[VariantName, VariantEvaluation]:
        return {
            "oracle": self.oracle,
            "reinjection": self.reinjection,
            "direct": self.direct,
            "mapped": self.mapped,
        }

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def as_numpy_float(values: object) -> FloatArray:
    """Convert NumPy-like or torch-like tensors to float64 without importing torch."""

    value = values
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    # NumPy cannot represent torch.bfloat16.  Convert torch-like values to the
    # precision this helper promises before crossing the NumPy boundary.  Using
    # ``double`` rather than ``float`` also avoids silently downcasting an
    # already-float64 tensor.
    double = getattr(value, "double", None)
    if callable(double):
        value = double()
    numpy = getattr(value, "numpy", None)
    if callable(numpy):
        value = numpy()
    return np.asarray(value, dtype=np.float64)


def log_softmax(logits: object, *, axis: int = -1) -> FloatArray:
    """Numerically stable log-softmax."""

    array = as_numpy_float(logits)
    if array.size == 0:
        raise ValueError("logits cannot be empty")
    maxima = np.max(array, axis=axis, keepdims=True)
    shifted = array - maxima
    logsumexp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True)) + maxima
    return np.asarray(array - logsumexp, dtype=np.float64)


def negative_log_likelihood(
    logits: object,
    target_ids: ArrayInput,
    *,
    mask: ArrayInput | None = None,
) -> float:
    """Mean next-token NLL for logits shaped ``(..., vocab)`` and integer labels."""

    log_probs = log_softmax(logits, axis=-1)
    if log_probs.ndim < 1:
        raise ValueError("logits must include a vocabulary dimension")
    vocab_size = log_probs.shape[-1]
    targets = np.asarray(target_ids, dtype=np.int64)
    expected_shape = log_probs.shape[:-1]
    if targets.shape != expected_shape:
        raise ValueError(
            f"target_ids shape {targets.shape} does not match logits prefix {expected_shape}"
        )
    if np.any((targets < 0) | (targets >= vocab_size)):
        raise ValueError("target_ids contains ids outside the vocabulary dimension")

    flat_log_probs = log_probs.reshape((-1, vocab_size))
    flat_targets = targets.reshape(-1)
    values = -flat_log_probs[np.arange(flat_targets.size), flat_targets]
    return _masked_mean(values, mask)


def perplexity_from_nll(nll: float) -> float:
    """Convert mean NLL to perplexity without overflowing to undefined values."""

    _require_nonnegative_finite(nll, "nll")
    if nll > math.log(np.finfo(np.float64).max):
        return math.inf
    return float(math.exp(nll))


def perplexity(logits: object, target_ids: ArrayInput, *, mask: ArrayInput | None = None) -> float:
    """Mean perplexity for logits and labels."""

    return perplexity_from_nll(negative_log_likelihood(logits, target_ids, mask=mask))


def kl_divergence_from_logits(
    reference_logits: object,
    candidate_logits: object,
    *,
    mask: ArrayInput | None = None,
) -> float:
    """Mean KL(reference || candidate) from unnormalized logits."""

    ref_log_probs = log_softmax(reference_logits, axis=-1)
    cand_log_probs = log_softmax(candidate_logits, axis=-1)
    if ref_log_probs.shape != cand_log_probs.shape:
        raise ValueError("reference and candidate logits must have the same shape")
    probabilities = np.exp(ref_log_probs)
    per_item = np.sum(probabilities * (ref_log_probs - cand_log_probs), axis=-1)
    # Roundoff can produce tiny negative values for equal distributions.
    per_item = np.maximum(per_item, 0.0)
    return _masked_mean(per_item.reshape(-1), mask)


def top1_agreement(
    reference_logits: object, candidate_logits: object, *, mask: ArrayInput | None = None
) -> float:
    """Fraction of positions where candidate and oracle argmax tokens match."""

    reference = as_numpy_float(reference_logits)
    candidate = as_numpy_float(candidate_logits)
    _require_same_shape(reference, candidate, "reference_logits", "candidate_logits")
    agreements = np.argmax(reference, axis=-1) == np.argmax(candidate, axis=-1)
    return _masked_mean(agreements.astype(np.float64).reshape(-1), mask)


def top_k_overlap(
    reference_logits: object,
    candidate_logits: object,
    *,
    k: int,
    mask: ArrayInput | None = None,
) -> float:
    """Mean fraction of oracle top-k tokens also present in candidate top-k tokens."""

    if k <= 0:
        raise ValueError("k must be positive")
    reference = as_numpy_float(reference_logits)
    candidate = as_numpy_float(candidate_logits)
    _require_same_shape(reference, candidate, "reference_logits", "candidate_logits")
    if reference.ndim < 1:
        raise ValueError("logits must include a vocabulary dimension")
    vocab_size = reference.shape[-1]
    if k > vocab_size:
        raise ValueError("k cannot exceed the vocabulary dimension")

    ref_top = _top_k_indices(reference, k).reshape((-1, k))
    cand_top = _top_k_indices(candidate, k).reshape((-1, k))
    overlaps = np.empty(ref_top.shape[0], dtype=np.float64)
    for index, ref_tokens in enumerate(ref_top):
        overlaps[index] = np.isin(ref_tokens, cand_top[index], assume_unique=False).sum() / k
    return _masked_mean(overlaps, mask)


def top_k_overlaps(
    reference_logits: object,
    candidate_logits: object,
    *,
    ks: Sequence[int],
    mask: ArrayInput | None = None,
) -> dict[int, float]:
    """Compute multiple top-k overlaps in one API-friendly mapping."""

    return {
        int(k): top_k_overlap(reference_logits, candidate_logits, k=int(k), mask=mask) for k in ks
    }


def cosine_similarity(
    reference: object, candidate: object, *, axis: int = -1, eps: float = 1e-12
) -> FloatArray:
    """Pairwise cosine similarity along ``axis`` with zero-vector protection."""

    if eps <= 0:
        raise ValueError("eps must be positive")
    ref = as_numpy_float(reference)
    cand = as_numpy_float(candidate)
    _require_same_shape(ref, cand, "reference", "candidate")
    numerator = np.sum(ref * cand, axis=axis)
    ref_norm = np.linalg.norm(ref, axis=axis)
    cand_norm = np.linalg.norm(cand, axis=axis)
    denominator = ref_norm * cand_norm
    values = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > eps
    )
    return np.asarray(np.clip(values, -1.0, 1.0), dtype=np.float64)


def mean_cosine_similarity(
    reference: object,
    candidate: object,
    *,
    axis: int = -1,
    mask: ArrayInput | None = None,
    eps: float = 1e-12,
) -> float:
    """Mean cosine similarity for attention outputs or hidden states."""

    values = cosine_similarity(reference, candidate, axis=axis, eps=eps)
    return _masked_mean(values.reshape(-1), mask)


def bootstrap_ci(
    samples: ArrayInput,
    *,
    statistic: Statistic | None = None,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int | None = 0,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for a one-dimensional sample.

    The default statistic is the mean. A fixed default seed makes test and report
    artifacts reproducible unless the caller opts into a different seed.
    """

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("samples cannot be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must be finite")
    stat = statistic if statistic is not None else _mean_statistic
    estimate = float(stat(values))
    _require_finite(estimate, "bootstrap statistic")

    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        draw_indices = rng.integers(0, values.size, size=values.size)
        replicates[index] = float(stat(values[draw_indices]))
    alpha = 1.0 - confidence
    lower, upper = np.percentile(replicates, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return ConfidenceInterval(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        confidence=float(confidence),
        n_resamples=int(n_resamples),
    )


def compute_task_retention(
    task: str,
    *,
    oracle_score: float,
    candidate_score: float,
    chance_floor: float,
    min_oracle_margin: float = 0.0,
) -> TaskRetention:
    """Compute raw and chance-floor-normalized task retention."""

    if min_oracle_margin < 0:
        raise ValueError("min_oracle_margin must be non-negative")
    _require_finite(oracle_score, "oracle_score")
    _require_finite(candidate_score, "candidate_score")
    _require_finite(chance_floor, "chance_floor")
    if oracle_score <= chance_floor:
        floor_normalized = math.nan
    else:
        floor_normalized = (candidate_score - chance_floor) / (oracle_score - chance_floor)
    raw = candidate_score / oracle_score if abs(oracle_score) > 1e-12 else math.nan
    return TaskRetention(
        task=task,
        oracle_score=float(oracle_score),
        candidate_score=float(candidate_score),
        chance_floor=float(chance_floor),
        raw_retention=float(raw),
        floor_normalized_retention=float(floor_normalized),
        oracle_meaningfully_above_floor=bool(oracle_score > chance_floor + min_oracle_margin),
    )


def compute_task_retentions(
    oracle_scores: Mapping[str, float],
    candidate_scores: Mapping[str, float],
    chance_floors: Mapping[str, float],
    *,
    min_oracle_margin: float = 0.0,
) -> dict[str, TaskRetention]:
    """Compute task retention for every task present in the oracle mapping."""

    retentions: dict[str, TaskRetention] = {}
    for task, oracle_score in oracle_scores.items():
        if task not in candidate_scores:
            raise ValueError(f"candidate_scores is missing task {task!r}")
        if task not in chance_floors:
            raise ValueError(f"chance_floors is missing task {task!r}")
        retentions[task] = compute_task_retention(
            task,
            oracle_score=oracle_score,
            candidate_score=candidate_scores[task],
            chance_floor=chance_floors[task],
            min_oracle_margin=min_oracle_margin,
        )
    return retentions


def mean_retention(
    retentions: Mapping[str, TaskRetention],
    *,
    floor_normalized: bool,
    require_meaningful_oracle: bool = True,
) -> float:
    """Mean raw or floor-normalized retention over eligible tasks."""

    values: list[float] = []
    for retention in retentions.values():
        if require_meaningful_oracle and not retention.oracle_meaningfully_above_floor:
            continue
        value = (
            retention.floor_normalized_retention if floor_normalized else retention.raw_retention
        )
        if math.isfinite(value):
            values.append(float(value))
    if not values:
        return math.nan
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def build_evaluation_result(
    *,
    oracle: VariantEvaluation,
    reinjection: VariantEvaluation,
    direct: VariantEvaluation,
    mapped: VariantEvaluation,
    chance_floors: Mapping[str, float] | None = None,
    min_oracle_margin: float = 0.0,
) -> EvaluationResult:
    """Build the required four-path result and mapped task retention aggregates."""

    floors = chance_floors or {}
    retentions: dict[str, TaskRetention] = {}
    if oracle.task_scores or mapped.task_scores or floors:
        retentions = compute_task_retentions(
            oracle.task_scores,
            mapped.task_scores,
            floors,
            min_oracle_margin=min_oracle_margin,
        )
    rollout_summary: dict[str, RolloutCollapseMetrics] = {}
    for variant in (oracle, reinjection, direct, mapped):
        if variant.rollout_collapse is not None:
            rollout_summary[variant.name] = variant.rollout_collapse
    return EvaluationResult(
        oracle=oracle,
        reinjection=reinjection,
        direct=direct,
        mapped=mapped,
        mapped_task_retentions=retentions,
        mean_raw_task_retention=mean_retention(retentions, floor_normalized=False),
        mean_floor_normalized_task_retention=mean_retention(retentions, floor_normalized=True),
        rollout_collapse_summary=rollout_summary,
    )


def prefix_language_model_metrics(
    logits: object,
    target_ids: ArrayInput,
    *,
    mask: ArrayInput | None = None,
) -> dict[str, float]:
    """Return NLL and perplexity for scored continuations."""

    nll = negative_log_likelihood(logits, target_ids, mask=mask)
    return {"nll": nll, "perplexity": perplexity_from_nll(nll)}


def next_token_quality_metrics(
    reference_logits: object,
    candidate_logits: object,
    *,
    ks: Sequence[int] = (5,),
    mask: ArrayInput | None = None,
) -> NextTokenMetrics:
    """Return KL, top-1 agreement, and top-k overlap versus the target oracle."""

    return {
        "kl_from_oracle": kl_divergence_from_logits(reference_logits, candidate_logits, mask=mask),
        "top1_agreement": top1_agreement(reference_logits, candidate_logits, mask=mask),
        "topk_overlap": top_k_overlaps(reference_logits, candidate_logits, ks=ks, mask=mask),
    }


def rollout_fidelity_metrics(
    oracle_token_ids: ArrayInput,
    candidate_token_ids: ArrayInput,
    *,
    mask: ArrayInput | None = None,
) -> RolloutFidelityMetrics:
    """Exact rollout fidelity versus oracle tokens.

    Returns per-rollout common-prefix lengths, aggregate token agreement, and
    exact-match rate. Inputs must be shaped ``(prompts, continuation_tokens)``.
    A mask of the same shape can exclude padded positions from token agreement,
    while common-prefix length is still computed over the visible rollout axis.
    """

    oracle, candidate = _paired_token_rollouts(oracle_token_ids, candidate_token_ids)
    prompts, continuation_tokens = oracle.shape
    agreements = oracle == candidate
    common_prefixes = [_common_prefix_length(agreements[row]) for row in range(prompts)]
    if mask is None:
        token_agreement_value = (
            float(np.mean(agreements.astype(np.float64))) if oracle.size else math.nan
        )
    else:
        token_agreement_value = _masked_mean(agreements.astype(np.float64).reshape(-1), mask)
    exact_matches = (
        np.all(agreements, axis=1) if continuation_tokens else np.ones(prompts, dtype=bool)
    )
    return {
        "prompts": int(prompts),
        "continuation_tokens": int(continuation_tokens),
        "per_rollout_common_prefix": [int(value) for value in common_prefixes],
        "mean_common_prefix": float(np.mean(common_prefixes)) if common_prefixes else math.nan,
        "token_agreement": token_agreement_value,
        "exact_match_rate": (
            float(np.mean(exact_matches.astype(np.float64))) if prompts else math.nan
        ),
    }


def ngram_loop_diagnostics(
    oracle_token_ids: ArrayInput,
    candidate_token_ids: ArrayInput,
    *,
    n: int = 4,
    loop_repetitions: int = 3,
) -> NGramLoopDiagnostics:
    """Repeated n-gram and loop diagnostics measured relative to an oracle rollout."""

    if n <= 0:
        raise ValueError("n must be positive")
    if loop_repetitions <= 1:
        raise ValueError("loop_repetitions must be greater than 1")
    oracle, candidate = _paired_token_rollouts(oracle_token_ids, candidate_token_ids)
    candidate_repeat = _mean_repeated_ngram_rate(candidate, n)
    oracle_repeat = _mean_repeated_ngram_rate(oracle, n)
    candidate_loop = _mean_loop_rate(candidate, n, loop_repetitions)
    oracle_loop = _mean_loop_rate(oracle, n, loop_repetitions)
    return {
        "n": int(n),
        "candidate_repeated_ngram_rate": candidate_repeat,
        "oracle_repeated_ngram_rate": oracle_repeat,
        "excess_repeated_ngram_rate": max(0.0, candidate_repeat - oracle_repeat),
        "candidate_loop_rate": candidate_loop,
        "oracle_loop_rate": oracle_loop,
        "excess_loop_rate": max(0.0, candidate_loop - oracle_loop),
    }


def rollout_quality_metrics(
    oracle_token_ids: ArrayInput,
    candidate_token_ids: ArrayInput,
    *,
    ns: Sequence[int] = (2, 3, 4),
    mask: ArrayInput | None = None,
    loop_repetitions: int = 3,
) -> RolloutQualityMetrics:
    """Build the backward-compatible rollout quality schema without collapse heuristics."""

    return RolloutQualityMetrics(
        fidelity=rollout_fidelity_metrics(oracle_token_ids, candidate_token_ids, mask=mask),
        ngram_diagnostics={
            int(n): ngram_loop_diagnostics(
                oracle_token_ids,
                candidate_token_ids,
                n=int(n),
                loop_repetitions=loop_repetitions,
            )
            for n in ns
        },
    )


def oracle_forced_multistep_fidelity(
    reference_logits: object,
    candidate_logits: object,
    *,
    checkpoints: Sequence[int] = (1, 8, 32, 128),
    mask: ArrayInput | None = None,
) -> OracleForcedFidelitySummary:
    """Per-step KL/top-1 and checkpoint summaries for oracle-forced decoding.

    Logits are shaped ``(..., steps, vocab)``. The final non-vocabulary axis is
    interpreted as oracle-forced step index. Checkpoints are clipped to available
    steps, allowing callers to request standard horizons such as 128 for shorter
    fixtures.
    """

    ref = as_numpy_float(reference_logits)
    cand = as_numpy_float(candidate_logits)
    _require_same_shape(ref, cand, "reference_logits", "candidate_logits")
    if ref.ndim < 2:
        raise ValueError("logits must include step and vocabulary dimensions")
    steps = ref.shape[-2]
    per_step_kl: list[float] = []
    per_step_top1: list[float] = []
    step_mask = None if mask is None else np.asarray(mask, dtype=np.float64)
    for step in range(steps):
        current_mask = None if step_mask is None else np.take(step_mask, step, axis=-1)
        per_step_kl.append(
            kl_divergence_from_logits(ref[..., step, :], cand[..., step, :], mask=current_mask)
        )
        per_step_top1.append(
            top1_agreement(ref[..., step, :], cand[..., step, :], mask=current_mask)
        )
    summaries: dict[int, OracleForcedCheckpointMetrics] = {}
    for checkpoint in checkpoints:
        horizon = min(int(checkpoint), steps)
        if checkpoint <= 0:
            raise ValueError("checkpoints must be positive")
        if horizon <= 0:
            raise ValueError("cannot summarize zero decoding steps")
        kl_values = per_step_kl[:horizon]
        top1_values = per_step_top1[:horizon]
        summaries[int(checkpoint)] = {
            "checkpoint": int(checkpoint),
            "steps_evaluated": int(horizon),
            "mean_kl_from_oracle": float(np.mean(kl_values)),
            "mean_top1_agreement": float(np.mean(top1_values)),
            "per_step_kl_from_oracle": list(kl_values),
            "per_step_top1_agreement": list(top1_values),
        }
    return {
        "checkpoints": summaries,
        "per_step_kl_from_oracle": per_step_kl,
        "per_step_top1_agreement": per_step_top1,
    }


def clamp_cosine_roundoff(value: float, *, tolerance: float = 1e-6) -> float:
    """Clamp tiny numerical excursions from the mathematical cosine range.

    Torch cosine kernels can return values such as ``1.000000119`` for identical
    BF16-derived vectors. Larger excursions remain errors rather than being hidden.
    """

    _require_finite(value, "cosine")
    if value < -1.0 - tolerance or value > 1.0 + tolerance:
        raise ValueError(
            f"cosine {value!r} exceeds [-1, 1] by more than tolerance {tolerance!r}"
        )
    return min(1.0, max(-1.0, float(value)))


def _top_k_indices(values: FloatArray, k: int) -> IntArray:
    indices = np.argpartition(values, kth=values.shape[-1] - k, axis=-1)[..., -k:]
    top_values = np.take_along_axis(values, indices, axis=-1)
    order = np.argsort(-top_values, axis=-1, kind="stable")
    return np.take_along_axis(indices, order, axis=-1).astype(np.int64)


def _paired_token_rollouts(first: ArrayInput, second: ArrayInput) -> tuple[IntArray, IntArray]:
    first_array = np.asarray(first, dtype=np.int64)
    second_array = np.asarray(second, dtype=np.int64)
    if first_array.shape != second_array.shape:
        raise ValueError(
            f"oracle_token_ids shape {first_array.shape} does not match "
            f"candidate_token_ids shape {second_array.shape}"
        )
    if first_array.ndim != 2:
        raise ValueError("token rollouts must be shaped (prompts, continuation_tokens)")
    return first_array, second_array


def _common_prefix_length(agreements: NDArray[np.bool_]) -> int:
    mismatches = np.flatnonzero(~agreements)
    if mismatches.size == 0:
        return int(agreements.size)
    return int(mismatches[0])


def _mean_repeated_ngram_rate(token_ids: IntArray, n: int) -> float:
    rates = [_repeated_ngram_rate(row, n) for row in token_ids]
    return float(np.mean(rates)) if rates else math.nan


def _repeated_ngram_rate(token_ids: IntArray, n: int) -> float:
    total = int(token_ids.size) - n + 1
    if total <= 0:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    repeated = 0
    for start in range(total):
        ngram = tuple(int(value) for value in token_ids[start : start + n])
        if ngram in seen:
            repeated += 1
        else:
            seen.add(ngram)
    return float(repeated / total)


def _mean_loop_rate(token_ids: IntArray, n: int, repetitions: int) -> float:
    rates = [_loop_rate(row, n, repetitions) for row in token_ids]
    return float(np.mean(rates)) if rates else math.nan


def _loop_rate(token_ids: IntArray, n: int, repetitions: int) -> float:
    window = n * repetitions
    total = int(token_ids.size) - window + 1
    if total <= 0:
        return 0.0
    loops = 0
    for start in range(total):
        base = token_ids[start : start + n]
        is_loop = True
        for repeat in range(1, repetitions):
            segment = token_ids[start + repeat * n : start + (repeat + 1) * n]
            if not np.array_equal(base, segment):
                is_loop = False
                break
        if is_loop:
            loops += 1
    return float(loops / total)


def _masked_mean(values: FloatArray, mask: ArrayInput | None) -> float:
    flat_values = values.reshape(-1)
    if flat_values.size == 0:
        raise ValueError("cannot average an empty array")
    if mask is None:
        result = float(np.mean(flat_values))
        _require_finite(result, "mean")
        return result
    weights = np.asarray(mask, dtype=np.float64).reshape(-1)
    if weights.shape != flat_values.shape:
        raise ValueError(
            f"mask shape {weights.shape} does not match values shape {flat_values.shape}"
        )
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        raise ValueError("mask must select at least one item")
    result = float(np.sum(flat_values * weights) / weight_sum)
    _require_finite(result, "masked mean")
    return result


def _mean_statistic(values: FloatArray) -> float:
    return float(np.mean(values))


def _require_same_shape(
    first: FloatArray, second: FloatArray, first_name: str, second_name: str
) -> None:
    if first.shape != second.shape:
        raise ValueError(
            f"{first_name} shape {first.shape} does not match {second_name} shape {second.shape}"
        )


def _require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_nonnegative_finite(value: float, name: str) -> None:
    _require_finite(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative")


def _require_probability(value: float, name: str) -> None:
    _require_finite(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


def _require_cosine(value: float, name: str) -> None:
    _require_finite(value, name)
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between -1 and 1")
