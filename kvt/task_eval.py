"""Model-agnostic evaluation utilities for task-specific cache adapters.

The module deliberately knows nothing about model frameworks.  Callers provide a
``PredictionCallback`` for each arm, which makes the complete evaluator usable in
CPU-only tests and with local, remote, or batched model runners.
"""

from __future__ import annotations

import importlib
import json
import math
import random
import re
import statistics
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAlias

Arm: TypeAlias = Literal["small_native", "generic_map", "task_map", "big_native"]
ScoreMode: TypeAlias = Literal["exact_match", "choice", "contains", "python"]
ARMS: tuple[Arm, ...] = ("small_native", "generic_map", "task_map", "big_native")
DEFAULT_TEST_SIZE = 100


class PredictionCallback(Protocol):
    """A framework-independent model runner for one row and one evaluation arm."""

    def __call__(self, row: Mapping[str, Any], arm: Arm) -> str: ...


Scorer: TypeAlias = Callable[[Mapping[str, Any], str], float]


@dataclass(frozen=True, slots=True)
class Prediction:
    """One arm's prediction and score for one held-out item."""

    item_id: str
    group_id: str
    arm: Arm
    prediction: str
    score: float
    output_length: int
    failure: str | None = None
    latency_seconds: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unknown evaluation arm: {self.arm!r}")
        if not self.item_id or not self.group_id:
            raise ValueError("item_id and group_id must be non-empty")
        if not math.isfinite(self.score):
            raise ValueError("score must be finite")
        if self.output_length < 0:
            raise ValueError("output_length must be non-negative")
        if self.latency_seconds is not None and self.latency_seconds < 0:
            raise ValueError("latency_seconds must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """A percentile grouped-bootstrap interval."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    n_resamples: int
    n_items: int
    n_groups: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Serializable result of a paired four-arm task evaluation."""

    n: int
    n_groups: int
    confidence: float
    n_resamples: int
    arms: Mapping[str, Mapping[str, Any]]
    paired_deltas: Mapping[str, ConfidenceInterval]
    gap_closed: ConfidenceInterval | None
    predictions: tuple[Prediction, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_predictions: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "n": self.n,
            "n_groups": self.n_groups,
            "confidence": self.confidence,
            "n_resamples": self.n_resamples,
            "arms": {key: dict(value) for key, value in self.arms.items()},
            "paired_deltas": {key: value.to_dict() for key, value in self.paired_deltas.items()},
            "gap_closed": self.gap_closed.to_dict() if self.gap_closed is not None else None,
            "metadata": dict(self.metadata),
        }
        if include_predictions:
            result["predictions"] = [prediction.to_dict() for prediction in self.predictions]
        return result

    def to_json(self, *, include_predictions: bool = True, indent: int = 2) -> str:
        return json.dumps(self.to_dict(include_predictions=include_predictions), indent=indent, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        return render_markdown(self)

    def write(self, json_path: str | Path, markdown_path: str | Path) -> None:
        Path(json_path).write_text(self.to_json(), encoding="utf-8")
        Path(markdown_path).write_text(self.to_markdown(), encoding="utf-8")


def normalize_answer(value: Any) -> str:
    """Normalize text for exact matching without making language-specific guesses."""

    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return " ".join(text.split())


def exact_match_score(row: Mapping[str, Any], prediction: str) -> float:
    reference = _reference(row)
    references = reference if _is_sequence(reference) else [reference]
    return float(any(normalize_answer(prediction) == normalize_answer(value) for value in references))


def extract_choice(value: Any) -> str | None:
    """Extract a multiple-choice label, preferring explicit standalone labels."""

    text = unicodedata.normalize("NFKC", str(value)).strip()
    patterns = (
        r"(?i)\b(?:answer|choice|option)\s*(?:is|:|=)?\s*[\(\[]?([A-Z]|\d+)[\)\]]?\b",
        r"^\s*[\(\[]?([A-Za-z]|\d+)[\)\].:]?\s*$",
        r"^\s*[\(\[]([A-Za-z]|\d+)[\)\]]",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).casefold()
    return None


def choice_score(row: Mapping[str, Any], prediction: str) -> float:
    expected = extract_choice(_reference(row))
    actual = extract_choice(prediction)
    return float(expected is not None and actual == expected)


def contains_score(row: Mapping[str, Any], prediction: str) -> float:
    """Return the fraction of required strings contained in the prediction.

    Required strings may be supplied as ``required``, ``required_facts``, or the
    row's ``reference``.  A scalar requires one string.  A sequence receives
    partial credit equal to the fraction found.
    """

    if "required" in row:
        required = row["required"]
    elif "required_facts" in row:
        required = row["required_facts"]
    else:
        required = _reference(row)
    values = list(required) if _is_sequence(required) else [required]
    if not values:
        raise ValueError("contains scoring requires at least one required string")
    haystack = normalize_answer(prediction)
    return sum(normalize_answer(value) in haystack for value in values) / len(values)


def load_python_scorer(import_path: str) -> Scorer:
    """Load ``module:function`` or ``module.function`` and validate it is callable."""

    module_name, separator, attribute = import_path.partition(":")
    if not separator:
        module_name, separator, attribute = import_path.rpartition(".")
    if not module_name or not attribute:
        raise ValueError("python scorer must be an import path like 'package.module:score'")
    scorer = getattr(importlib.import_module(module_name), attribute)
    if not callable(scorer):
        raise TypeError(f"python scorer {import_path!r} is not callable")
    return scorer


def make_scorer(mode: ScoreMode, *, plugin: str | Scorer | None = None) -> Scorer:
    if mode == "exact_match":
        return exact_match_score
    if mode == "choice":
        return choice_score
    if mode == "contains":
        return contains_score
    if mode == "python":
        if plugin is None:
            raise ValueError("python scoring requires a plugin")
        return load_python_scorer(plugin) if isinstance(plugin, str) else plugin
    raise ValueError(f"unsupported scoring mode: {mode!r}")


def validate_selection(rows: Sequence[Mapping[str, Any]], *, n: int = DEFAULT_TEST_SIZE) -> tuple[Mapping[str, Any], ...]:
    """Validate and return the exact held-out selection required for evaluation."""

    if n != DEFAULT_TEST_SIZE:
        raise ValueError(f"final task-adapter evaluation requires n={DEFAULT_TEST_SIZE}, got {n}")
    if len(rows) != n:
        raise ValueError(f"expected exactly {n} selected rows, got {len(rows)}")
    seen: set[str] = set()
    selected: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows):
        item_id = str(row.get("id", "")).strip()
        group_id = str(row.get("group_id", "")).strip()
        if not item_id or not group_id:
            raise ValueError(f"row {index} must have non-empty id and group_id")
        if item_id in seen:
            raise ValueError(f"duplicate selected item id: {item_id}")
        seen.add(item_id)
        selected.append(row)
    return tuple(selected)


def grouped_bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[str],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Bootstrap a mean by resampling whole groups with replacement."""

    _validate_bootstrap_inputs(values, groups, confidence, n_resamples)
    group_values = _group_values(values, groups)
    rng = random.Random(seed)
    labels = tuple(group_values)
    draws: list[float] = []
    for _ in range(n_resamples):
        sample: list[float] = []
        for _ in labels:
            sample.extend(group_values[rng.choice(labels)])
        draws.append(statistics.fmean(sample))
    alpha = (1.0 - confidence) / 2.0
    return ConfidenceInterval(
        estimate=statistics.fmean(values),
        lower=_percentile(draws, alpha),
        upper=_percentile(draws, 1.0 - alpha),
        confidence=confidence,
        n_resamples=n_resamples,
        n_items=len(values),
        n_groups=len(labels),
    )


def paired_grouped_bootstrap_ci(
    left: Sequence[float],
    right: Sequence[float],
    groups: Sequence[str],
    **kwargs: Any,
) -> ConfidenceInterval:
    """Grouped bootstrap CI for the paired item-level difference ``left-right``."""

    if len(left) != len(right):
        raise ValueError("paired samples must have equal lengths")
    return grouped_bootstrap_ci([a - b for a, b in zip(left, right)], groups, **kwargs)


def gap_closed(candidate: float, small_native: float, big_native: float, *, atol: float = 1e-12) -> float | None:
    """Fraction of the native-small to native-big score gap recovered.

    Returns ``None`` when the native gap is zero (or numerically indistinguishable
    from zero). Values are intentionally not clipped, so regressions and
    improvements beyond the large model remain visible.
    """

    values = (candidate, small_native, big_native)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("gap-closed inputs must be finite")
    denominator = big_native - small_native
    if math.isclose(denominator, 0.0, rel_tol=0.0, abs_tol=atol):
        return None
    return (candidate - small_native) / denominator


def grouped_bootstrap_gap_closed_ci(
    candidate: Sequence[float],
    small_native: Sequence[float],
    big_native: Sequence[float],
    groups: Sequence[str],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    atol: float = 1e-12,
) -> ConfidenceInterval | None:
    """Paired grouped-bootstrap interval for gap closed.

    Replicates whose sampled native gap is zero are omitted.  If the observed gap
    is zero, or every replicate is undefined, the statistic is reported as
    unavailable rather than as infinity or a fabricated zero.
    """

    if not (len(candidate) == len(small_native) == len(big_native) == len(groups)):
        raise ValueError("gap-closed samples and groups must have equal lengths")
    _validate_bootstrap_inputs(candidate, groups, confidence, n_resamples)
    estimate = gap_closed(
        statistics.fmean(candidate), statistics.fmean(small_native), statistics.fmean(big_native), atol=atol
    )
    if estimate is None:
        return None
    triples: dict[str, list[tuple[float, float, float]]] = {}
    for candidate_value, small_value, big_value, group in zip(candidate, small_native, big_native, groups):
        triples.setdefault(str(group), []).append((candidate_value, small_value, big_value))
    labels = tuple(triples)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sample = [triple for _ in labels for triple in triples[rng.choice(labels)]]
        value = gap_closed(
            statistics.fmean(item[0] for item in sample),
            statistics.fmean(item[1] for item in sample),
            statistics.fmean(item[2] for item in sample),
            atol=atol,
        )
        if value is not None and math.isfinite(value):
            draws.append(value)
    if not draws:
        return None
    alpha = (1.0 - confidence) / 2.0
    return ConfidenceInterval(
        estimate=estimate,
        lower=_percentile(draws, alpha),
        upper=_percentile(draws, 1.0 - alpha),
        confidence=confidence,
        n_resamples=n_resamples,
        n_items=len(candidate),
        n_groups=len(labels),
    )


def evaluate(
    rows: Sequence[Mapping[str, Any]],
    predict: PredictionCallback,
    *,
    scoring: ScoreMode = "exact_match",
    plugin: str | Scorer | None = None,
    n: int = DEFAULT_TEST_SIZE,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationReport:
    """Run all four arms on the same validated held-out rows."""

    selected = validate_selection(rows, n=n)
    scorer = make_scorer(scoring, plugin=plugin)
    predictions: list[Prediction] = []
    scores: dict[Arm, list[float]] = {arm: [] for arm in ARMS}
    lengths: dict[Arm, list[int]] = {arm: [] for arm in ARMS}
    failures: dict[Arm, int] = {arm: 0 for arm in ARMS}
    groups = [str(row["group_id"]) for row in selected]

    for row in selected:
        for arm in ARMS:
            failure: str | None = None
            try:
                output = predict(row, arm)
                if not isinstance(output, str):
                    raise TypeError("prediction callback must return str")
                score = float(scorer(row, output))
                if not math.isfinite(score):
                    raise ValueError("scorer returned a non-finite value")
            except Exception as error:  # Evaluation records failures instead of losing paired rows.
                output = ""
                score = 0.0
                failure = f"{type(error).__name__}: {error}"
                failures[arm] += 1
            length = len(output)
            scores[arm].append(score)
            lengths[arm].append(length)
            predictions.append(
                Prediction(
                    item_id=str(row["id"]),
                    group_id=str(row["group_id"]),
                    arm=arm,
                    prediction=output,
                    score=score,
                    output_length=length,
                    failure=failure,
                )
            )

    arm_summaries: dict[str, Mapping[str, Any]] = {}
    for offset, arm in enumerate(ARMS):
        score_ci = grouped_bootstrap_ci(
            scores[arm], groups, confidence=confidence, n_resamples=n_resamples, seed=seed + offset
        )
        arm_summaries[arm] = {
            "score": score_ci.to_dict(),
            "mean_output_length": statistics.fmean(lengths[arm]),
            "failures": failures[arm],
        }

    deltas: dict[str, ConfidenceInterval] = {}
    for offset, baseline in enumerate(("small_native", "generic_map", "big_native")):
        deltas[f"task_map_minus_{baseline}"] = paired_grouped_bootstrap_ci(
            scores["task_map"],
            scores[baseline],
            groups,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed + 10 + offset,
        )
    gap = grouped_bootstrap_gap_closed_ci(
        scores["task_map"],
        scores["small_native"],
        scores["big_native"],
        groups,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed + 20,
    )
    return EvaluationReport(
        n=n,
        n_groups=len(set(groups)),
        confidence=confidence,
        n_resamples=n_resamples,
        arms=arm_summaries,
        paired_deltas=deltas,
        gap_closed=gap,
        predictions=tuple(predictions),
        metadata={"scoring": scoring, **dict(metadata or {})},
    )


def render_markdown(report: EvaluationReport) -> str:
    """Render a stable human-readable result table."""

    lines = [
        "# Task-adapter evaluation",
        "",
        f"Paired evaluation on **{report.n} items** from **{report.n_groups} groups**. ",
        f"Intervals are {report.confidence:.0%} document-grouped bootstrap CIs ",
        f"with {report.n_resamples:,} resamples.",
        "",
        "## Arms",
        "",
        "| Arm | Score (CI) | Mean output length | Failures |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        summary = report.arms[arm]
        lines.append(
            f"| `{arm}` | {_format_ci(summary['score'])} | "
            f"{summary['mean_output_length']:.2f} | {summary['failures']} |"
        )
    lines.extend(["", "## Paired comparisons", "", "| Comparison | Difference (CI) |", "|---|---:|"])
    for name, interval in report.paired_deltas.items():
        lines.append(f"| `{name}` | {_format_ci(interval.to_dict())} |")
    lines.extend(["", "## Gap closed", ""])
    if report.gap_closed is None:
        lines.append("Unavailable because the native-small to native-big score gap is zero.")
    else:
        lines.append(f"Task map recovered **{_format_ci(report.gap_closed.to_dict(), percent=True)}** of the native gap.")
    return "\n".join(lines) + "\n"


def write_report(
    report: EvaluationReport,
    json_path: str | Path,
    markdown_path: str | Path,
) -> None:
    report.write(json_path, markdown_path)


def _reference(row: Mapping[str, Any]) -> Any:
    if "reference" not in row:
        raise ValueError("scoring row has no reference")
    return row["reference"]


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _validate_bootstrap_inputs(
    values: Sequence[float], groups: Sequence[str], confidence: float, n_resamples: int
) -> None:
    if not values or len(values) != len(groups):
        raise ValueError("values and groups must be non-empty and have equal lengths")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("bootstrap values must be finite")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")


def _group_values(values: Sequence[float], groups: Sequence[str]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for value, group in zip(values, groups):
        result.setdefault(str(group), []).append(float(value))
    return result


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _format_ci(interval: Mapping[str, Any], *, percent: bool = False) -> str:
    scale = 100.0 if percent else 1.0
    suffix = "%" if percent else ""
    return (
        f"{float(interval['estimate']) * scale:.2f}{suffix} "
        f"[{float(interval['lower']) * scale:.2f}{suffix}, {float(interval['upper']) * scale:.2f}{suffix}]"
    )


__all__ = [
    "ARMS",
    "DEFAULT_TEST_SIZE",
    "Arm",
    "ConfidenceInterval",
    "EvaluationReport",
    "Prediction",
    "PredictionCallback",
    "choice_score",
    "contains_score",
    "evaluate",
    "exact_match_score",
    "extract_choice",
    "gap_closed",
    "grouped_bootstrap_ci",
    "grouped_bootstrap_gap_closed_ci",
    "load_python_scorer",
    "make_scorer",
    "normalize_answer",
    "paired_grouped_bootstrap_ci",
    "render_markdown",
    "validate_selection",
    "write_report",
]
