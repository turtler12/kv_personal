"""Opt-in source-only prefill path; frozen experiment code remains unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .cross_family_alignment_fast import apply_alignment
from .cross_family_preprocessing import PrefixPreprocessor


@dataclass
class PrefillResult:
    output: Any
    source_tokens: int
    prefix_tokens: int
    suffix_tokens: int
    raw_content: Tensor
    aligned_content: Tensor
    mapped_content: Tensor


@torch.no_grad()
def mapped_prefill(
    experiment: Any, implementation: Any, preprocessor: PrefixPreprocessor,
    prefix: str, suffix: str, *, overlap: bool = False,
    control: str = "mapped",
) -> PrefillResult:
    """First receiver forward with translated cache and suffix IDs only.

    Timing belongs to the caller. This function has no device synchronizations;
    synchronize only outside the entire call for overlap latency measurement.
    Wrong-source uses its actual alternate prefix as ``prefix``. Source-zero
    zeros source features after alignment, keeping the identical alignment plan.
    """
    if getattr(experiment.args, "alignment", "overlap") != "overlap":
        raise ValueError("optimized prefill currently supports overlap alignment only")
    if control not in {"mapped", "sourcezero", "targetzero"}:
        raise ValueError("unknown control")
    if experiment.mapper is None:
        raise ValueError("a trained/fixed mapper is required")

    def source_prefill(ids: tuple[int, ...]) -> Any:
        source_ids = torch.tensor([ids], dtype=torch.long, device=experiment.device)
        return experiment.source(input_ids=source_ids, use_cache=True, logits_to_keep=1)

    prepared, source_output = preprocessor.prefill(prefix, source_prefill, overlap=overlap)
    content = implementation.content_cache(source_output.past_key_values, experiment.source)
    del source_output
    if isinstance(prepared.plan, Tensor):
        aligned = torch.matmul(prepared.plan.to(experiment.device), content)
    else:
        aligned = apply_alignment(content, prepared.plan.to(experiment.device))
    if control == "sourcezero":
        aligned = torch.zeros_like(aligned)
    mapped = experiment.mapper(aligned)
    if control == "targetzero":
        mapped = torch.zeros_like(mapped)
    cache = implementation.cache_from_content(mapped, experiment.target, experiment.args.normalize_keys)
    ids = experiment.ids(experiment.target_tokenizer, suffix)
    output = experiment.target(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return PrefillResult(output, len(prepared.source.ids), len(prepared.target.ids),
                         int(ids.shape[-1]), content, aligned, mapped)
