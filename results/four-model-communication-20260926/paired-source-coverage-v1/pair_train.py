"""Matched paired-source training core for the controlled objective ablation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence


UPDATES = 116
EPOCHS = 4
PAIR_COUNT = 29
LR = 3e-5
MSE_WEIGHT = 0.02
KL_WEIGHT = 1.0
RANKING_MARGIN = 1.0
CLIP_NORM = 1.0
ARMS = {"broad": 1.0, "repetition": 1.0}


class PairTrainingError(RuntimeError):
    """The matched paired-source objective or execution contract changed."""


@dataclass(frozen=True, slots=True)
class PairVariant:
    """One source/prefix/gold member of a same-question factual pair."""

    name: str
    source: Any
    alignment: Any
    source_tokens: int
    prefix_ids: tuple[int, ...]
    suffix_ids: tuple[int, ...]
    gold_ids: tuple[int, ...]
    eos_id: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PairedCase:
    """Original and counterfactual variants for one bound TRAIN case."""

    case_id: str
    category: str
    question: str
    original: PairVariant
    counterfactual: PairVariant


@dataclass(frozen=True, slots=True)
class TeacherResult:
    """Frozen native Phi supervision for one variant."""

    logits: Any
    target_content: Any


@dataclass(frozen=True, slots=True)
class MappedResult:
    """Graph-connected mapped content and its recipient cache."""

    content: Any
    cache: Any


@dataclass(frozen=True, slots=True)
class PairRuntime:
    """Bridges the frozen campaign runtime without loading models here."""

    ids: Callable[[Sequence[int]], Any]
    teacher: Callable[[PairVariant], TeacherResult]
    map_source: Callable[[Any, Any, Any], MappedResult]
    prefix_mse: Callable[[Any, Any, Any], Any]
    forward_cached_training: Callable[[Any, Any, int, str], Any]
    source_fingerprint: Callable[[Any], Any] | None = None


def _tensor_snapshot(tensor: Any) -> tuple[Any, ...]:
    return (
        tuple(tensor.shape),
        str(tensor.dtype),
        str(tensor.device),
        int(tensor.data_ptr()),
        int(getattr(tensor, "_version", -1)),
    )


def _source_snapshot(runtime: PairRuntime, source: Any) -> Any:
    if runtime.source_fingerprint is not None:
        return runtime.source_fingerprint(source)
    return _tensor_snapshot(source)


def _validate_variant(torch: Any, value: PairVariant, expected_name: str) -> None:
    if value.name != expected_name:
        raise PairTrainingError("paired variant names changed")
    if (
        not isinstance(value.source, torch.Tensor)
        or not value.source.is_floating_point()
        or value.source.requires_grad
        or value.source.ndim != 3
        or int(value.source.shape[-2]) != value.source_tokens
        or value.source_tokens < 1
        or not bool(torch.isfinite(value.source).all())
    ):
        raise PairTrainingError("source content is not finite frozen [layer, token, width]")
    for label, ids in (
        ("prefix", value.prefix_ids),
        ("suffix", value.suffix_ids),
        ("gold", value.gold_ids),
    ):
        if not ids or any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in ids):
            raise PairTrainingError(f"{label} token IDs are invalid")
    if (
        not isinstance(value.eos_id, int)
        or isinstance(value.eos_id, bool)
        or value.eos_id < 0
        or value.gold_ids[-1] != value.eos_id
    ):
        raise PairTrainingError("gold supervision must terminate with the frozen EOS token")


def validate_pairs(torch: Any, pairs: Sequence[PairedCase]) -> None:
    """Validate the exact fixed 29-pair, four-category training inventory."""

    if len(pairs) != PAIR_COUNT or len({pair.case_id for pair in pairs}) != PAIR_COUNT:
        raise PairTrainingError("paired training requires 29 distinct case IDs")
    counts = {name: 0 for name in ("comparison", "lookup", "prose", "relation")}
    for pair in pairs:
        if not pair.case_id or not pair.question or pair.category not in counts:
            raise PairTrainingError("paired case identity or category changed")
        counts[pair.category] += 1
        _validate_variant(torch, pair.original, "original")
        _validate_variant(torch, pair.counterfactual, "counterfactual")
        if (
            pair.original.prefix_ids == pair.counterfactual.prefix_ids
            or len(pair.original.prefix_ids) != len(pair.counterfactual.prefix_ids)
            or pair.original.suffix_ids != pair.counterfactual.suffix_ids
            or pair.original.gold_ids == pair.counterfactual.gold_ids
            or pair.original.eos_id != pair.counterfactual.eos_id
            or pair.original.source_tokens != pair.counterfactual.source_tokens
            or pair.original.source.shape != pair.counterfactual.source.shape
        ):
            raise PairTrainingError("same-query pair geometry or factual contrast changed")
    if counts != {"comparison": 7, "lookup": 4, "prose": 7, "relation": 11}:
        raise PairTrainingError("paired training category inventory changed")


def token_normalized_ranking_loss(
    torch: Any,
    own_logits: Any,
    crossed_logits: Any,
    labels: Any,
    *,
    margin: float = RANKING_MARGIN,
) -> tuple[Any, Any, Any]:
    """Require the matching source to beat the crossed source by margin nats/token."""

    if margin != RANKING_MARGIN:
        raise PairTrainingError("ranking margin is frozen at one nat per token")
    functional = torch.nn.functional
    own_nll = functional.cross_entropy(
        own_logits.reshape(-1, own_logits.shape[-1]), labels.flatten()
    )
    crossed_nll = functional.cross_entropy(
        crossed_logits.reshape(-1, crossed_logits.shape[-1]), labels.flatten()
    )
    ranking = functional.relu(own_nll - crossed_nll + margin)
    return ranking, own_nll, crossed_nll


def _logits(output: Any) -> Any:
    value = output.get("logits") if isinstance(output, Mapping) else getattr(output, "logits", output)
    return value


def _variant_backward(
    torch: Any,
    runtime: PairRuntime,
    adapter: Any,
    matching: PairVariant,
    crossed: PairVariant,
    *,
    ranking_coefficient: float,
    purpose_prefix: str,
) -> dict[str, float]:
    functional = torch.nn.functional
    matching_before = _source_snapshot(runtime, matching.source)
    crossed_before = _source_snapshot(runtime, crossed.source)
    with torch.no_grad():
        teacher = runtime.teacher(matching)
    if teacher.logits.requires_grad or teacher.target_content.requires_grad:
        raise PairTrainingError("native teacher or prefix target retained a gradient graph")
    own = runtime.map_source(adapter, matching.source, matching.alignment)
    own_ids = matching.suffix_ids + matching.gold_ids[:-1]
    labels = runtime.ids(matching.gold_ids)
    own_logits = _logits(runtime.forward_cached_training(
        runtime.ids(own_ids), own.cache, len(matching.gold_ids), f"{purpose_prefix}:own"
    )).float()
    crossed_map = runtime.map_source(adapter, crossed.source, crossed.alignment)
    crossed_logits = _logits(runtime.forward_cached_training(
        runtime.ids(own_ids), crossed_map.cache, len(matching.gold_ids),
        f"{purpose_prefix}:crossed"
    )).float()
    expected_shape = (1, len(matching.gold_ids))
    if (
        tuple(own_logits.shape[:-1]) != expected_shape
        or tuple(crossed_logits.shape) != tuple(own_logits.shape)
        or tuple(teacher.logits.shape) != tuple(own_logits.shape)
        or tuple(labels.shape) not in {(len(matching.gold_ids),), expected_shape}
        or tuple(own.content.shape) != tuple(teacher.target_content.shape)
        or own.cache is None
        or crossed_map.cache is None
        or not own.content.requires_grad
        or not crossed_map.content.requires_grad
        or not own_logits.requires_grad
        or not crossed_logits.requires_grad
        or not bool(torch.isfinite(own_logits).all())
        or not bool(torch.isfinite(crossed_logits).all())
        or not bool(torch.isfinite(teacher.logits).all())
        or not bool(torch.isfinite(teacher.target_content).all())
    ):
        raise PairTrainingError(
            "paired teacher, recipient, graph, labels, or prefix target contract changed"
        )
    ranking, own_nll, crossed_nll = token_normalized_ranking_loss(
        torch, own_logits, crossed_logits, labels
    )
    kl = functional.kl_div(
        own_logits.log_softmax(-1), teacher.logits.float().softmax(-1), reduction="batchmean"
    ) / len(matching.gold_ids)
    mse = runtime.prefix_mse(adapter, own.content, teacher.target_content)
    if getattr(mse, "ndim", None) != 0:
        raise PairTrainingError("normalized prefix MSE must be a scalar")
    total = (own_nll + KL_WEIGHT * kl + MSE_WEIGHT * mse
             + ranking_coefficient * ranking) / 2
    if not bool(torch.isfinite(total)):
        raise PairTrainingError("paired objective became nonfinite")
    total.backward()
    if (
        _source_snapshot(runtime, matching.source) != matching_before
        or _source_snapshot(runtime, crossed.source) != crossed_before
    ):
        raise PairTrainingError("source capture mutated during paired training")
    values = {
        "loss": float(total.detach()),
        "ce": float(own_nll.detach()),
        "kl": float(kl.detach()),
        "mse": float(mse.detach()),
        "ranking": float(ranking.detach()),
        "own_nll": float(own_nll.detach()),
        "crossed_nll": float(crossed_nll.detach()),
        "margin": float((crossed_nll - own_nll).detach()),
    }
    if any(not math.isfinite(value) for value in values.values()):
        raise PairTrainingError("paired objective record became nonfinite")
    return values


def run_matched_arm(
    torch: Any,
    runtime: PairRuntime,
    adapter: Any,
    pairs: Sequence[PairedCase],
    *,
    arm: str,
    schedule: Sequence[str],
    observer: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one exact 116-update arm with a fresh AdamW optimizer."""

    validate_pairs(torch, pairs)
    if arm not in ARMS:
        raise PairTrainingError("unknown matched objective arm")
    parameters = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    if (
        not parameters
        or any(parameter.dtype != torch.float32 or not bool(torch.isfinite(parameter).all())
               for parameter in parameters)
    ):
        raise PairTrainingError("adapter trainable parameters must be finite FP32")
    ranking_coefficient = ARMS[arm]
    optimizer = torch.optim.AdamW(parameters, lr=LR, eps=1e-6, foreach=False)
    adapter.train()
    records: list[dict[str, Any]] = []
    indexed = {pair.case_id: pair for pair in pairs}
    if (
        len(schedule) != UPDATES
        or any(not isinstance(case_id, str) or case_id not in indexed for case_id in schedule)
    ):
        raise PairTrainingError("matched schedule no longer has 116 bound updates")
    for step, case_id in enumerate(schedule, 1):
        pair = indexed[case_id]
        epoch = 1 + (step - 1) // PAIR_COUNT
        optimizer.zero_grad(set_to_none=True)
        original = _variant_backward(
            torch, runtime, adapter, pair.original, pair.counterfactual,
            ranking_coefficient=ranking_coefficient,
            purpose_prefix=f"step-{step:05d}:original",
        )
        counterfactual = _variant_backward(
            torch, runtime, adapter, pair.counterfactual, pair.original,
            ranking_coefficient=ranking_coefficient,
            purpose_prefix=f"step-{step:05d}:counterfactual",
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters, CLIP_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        record = {
            "step": step,
            "epoch": epoch,
            "case_id": pair.case_id,
            "category": pair.category,
            "arm": arm,
            "ranking_coefficient": ranking_coefficient,
            "ranking_margin": RANKING_MARGIN,
            "grad_norm": float(grad_norm),
            "original": original,
            "counterfactual": counterfactual,
            "mapped_forward_count": 4,
            "teacher_forward_count": 2,
            "optimizer_updates": 1,
        }
        if not math.isfinite(record["grad_norm"]):
            raise PairTrainingError("adapter gradient norm became nonfinite")
        records.append(record)
        if observer is not None:
            observer(record)
    return {
        "arm": arm,
        "updates": len(records),
        "epochs": EPOCHS,
        "case_count": len(pairs),
        "schedule_case_ids": list(schedule),
        "ranking_coefficient": ranking_coefficient,
        "fresh_optimizer": True,
        "optimizer": {
            "name": "AdamW", "lr": LR, "eps": 1e-6,
            "weight_decay": 0.01, "foreach": False,
        },
        "mapped_forward_count": 4 * len(records),
        "teacher_forward_count": 2 * len(records),
        "records": records,
        "quality_certified": False,
        "promotion_allowed": False,
    }


__all__ = [
    "ARMS",
    "MappedResult",
    "PairedCase",
    "PairRuntime",
    "PairTrainingError",
    "PairVariant",
    "TeacherResult",
    "run_matched_arm",
    "token_normalized_ranking_loss",
    "validate_pairs",
]
