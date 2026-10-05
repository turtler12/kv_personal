"""Benchmark spec + deterministic row loader for QA tasks (PIQA, HellaSwag)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..data import select_deterministic_samples


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    exact_id: str
    prompt: str
    choices: list[str]  # leading-space prefixed, as the research pipeline does
    label: int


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
    chance_floor: float
    num_choices: int
    default_examples: int
    build_choices: Callable[[Mapping[str, Any]], list[str]]
    namespace: str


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
        rows.append(
            BenchmarkRow(
                exact_id=sample.exact_id,
                prompt=sample.text,
                choices=spec.build_choices(sample.metadata),
                label=int(sample.metadata[spec.label_key]),
            )
        )
    return rows
