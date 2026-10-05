"""Benchmark spec + deterministic row loader for QA tasks (PIQA, HellaSwag)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..data import select_deterministic_samples


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    exact_id: str
    prompt: str  # full prompt == context + tail when split; native prefills this whole
    choices: list[str]  # leading-space prefixed, as the research pipeline does
    label: int
    # Optional context/tail split for the A->B transfer arm. `context` is the leading span
    # (e.g. a QuALITY article) and `tail` the trailing span (e.g. the question); together they
    # equal `prompt`. They let the transfer arm vary WHERE prefill (model A) hands off to the
    # decode model B: prefill context-only (B sees the tail) or prefill the whole prompt (B only
    # decodes the answer). Both None -> no split; the bridge uses its last-token boundary.
    context: str | None = None
    tail: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    name: str
    dataset_id: str
    revision: str
    split: str
    text_key: str  # becomes the prompt
    id_key: str | None
    hf_name: str | None  # dataset config name
    metadata_keys: tuple[str, ...]
    label_key: str
    num_choices: int  # nominal option count (informational); true chance is computed per-row
    default_examples: int
    build_choices: Callable[[Mapping[str, Any]], list[str]]
    namespace: str
    prompt_template: str = "{text}"  # e.g. "Question: {text}\nAnswer:" for QA datasets
    build_label: Callable[[Mapping[str, Any]], int] | None = None  # for non-int labels (ARC answerKey)
    # Context/tail builders for reading-comprehension tasks whose prompt spans >1 dynamic field
    # (e.g. article + question). When `build_context` is set, the prompt is `context + tail`
    # and the two spans are carried on the row so the transfer arm can split prefill there.
    build_context: Callable[[Mapping[str, Any]], str] | None = None
    build_tail: Callable[[Mapping[str, Any]], str] | None = None


# ---- registry: benchmark modules self-register; the package auto-imports them ----
BENCHMARKS: dict[str, "BenchmarkSpec"] = {}


def register(spec: BenchmarkSpec) -> BenchmarkSpec:
    """Register a benchmark so `--benchmarks <name>` and the heatmaps can use it."""
    BENCHMARKS[spec.name] = spec
    return spec


def mc_benchmark(
    name: str,
    dataset_id: str,
    revision: str,
    *,
    question_key: str,
    choices: Callable[[Mapping[str, Any]], list[str]],
    label: Callable[[Mapping[str, Any]], int] | str = "label",
    metadata_keys: Sequence[str],
    split: str = "validation",
    hf_name: str | None = None,
    id_key: str | None = None,
    num_choices: int = 4,
    examples: int = 500,
    prompt_template: str = "{text}",
    context: Callable[[Mapping[str, Any]], str] | None = None,
    tail: Callable[[Mapping[str, Any]], str] | None = None,
) -> BenchmarkSpec:
    """Concise constructor for a multiple-choice benchmark (auto namespace + defaults).

    `choices` maps a row's metadata -> list of option strings (prefix each with a space).
    `label` is either the int-label metadata key (str) or a function -> correct option index.
    `context`/`tail` (optional, together) build a split prompt whose leading span (context,
    e.g. an article) can be prefilled on model A while the trailing span (tail, e.g. the
    question) runs on model B. Set both or neither; fields they read must be in `metadata_keys`.
    When set they replace `prompt_template` (the prompt becomes `context + tail`).
    """
    if (context is None) != (tail is None):
        raise ValueError("pass both `context` and `tail` for a split prompt, or neither")
    return BenchmarkSpec(
        name=name, dataset_id=dataset_id, revision=revision, split=split,
        text_key=question_key, id_key=id_key, hf_name=hf_name,
        metadata_keys=tuple(metadata_keys),
        label_key=label if isinstance(label, str) else "label",
        num_choices=num_choices, default_examples=examples, build_choices=choices,
        namespace=f"qwen3-kv-transfer-{name}-v1", prompt_template=prompt_template,
        build_label=None if isinstance(label, str) else label,
        build_context=context, build_tail=tail,
    )


def load_benchmark_rows(spec: BenchmarkSpec, *, examples: int | None = None) -> list[BenchmarkRow]:
    """Deterministically select rows for one benchmark (identical to the research selection)."""

    from datasets import load_dataset  # lazy

    dataset = load_dataset(
        spec.dataset_id, name=spec.hf_name, split=spec.split, revision=spec.revision
    )
    count = examples or spec.default_examples
    manifest = select_deterministic_samples(
        dataset,
        dataset_name=spec.dataset_id,
        split=spec.split,
        count=count,
        text_key=spec.text_key,
        id_key=spec.id_key,
        namespace=spec.namespace,
        metadata_keys=spec.metadata_keys,
    )
    rows: list[BenchmarkRow] = []
    for sample in manifest.samples:
        label = (
            spec.build_label(sample.metadata)
            if spec.build_label is not None
            else int(sample.metadata[spec.label_key])
        )
        if spec.build_context is not None:
            assert spec.build_tail is not None  # mc_benchmark enforces both-or-neither
            context = spec.build_context(sample.metadata)
            tail = spec.build_tail(sample.metadata)
            prompt = context + tail
        else:
            context = tail = None
            prompt = spec.prompt_template.format(text=sample.text)
        rows.append(
            BenchmarkRow(
                exact_id=sample.exact_id,
                prompt=prompt,
                choices=spec.build_choices(sample.metadata),
                label=label,
                context=context,
                tail=tail,
            )
        )
    return rows
