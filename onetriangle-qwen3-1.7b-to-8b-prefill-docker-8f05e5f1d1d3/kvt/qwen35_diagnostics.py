"""Deterministic real-weight diagnostics for Qwen3.5 hybrid-state mappers.

The diagnostics compare one or more :class:`~kvt.qwen35_map.Qwen35Map`
artifacts on the frozen generic-mix and generic-selfstudy held-out splits.  They
reuse the receiver tokenizer, typed Qwen3.5 cache, native DynamicCache rebuild,
and exact registry pins used by fitting and mapped continuation.

Metrics are deliberately behavioral as well as reconstructive:

* full-vocabulary forward KL at the receiver boundary;
* native receiver, native source, mapped, and zero-state controls;
* normalized Frobenius error and cosine by mapped slot family;
* greedy entropy and deterministic collapse indicators;
* any requested receiver-native tail lengths.

No wall-clock time, timestamps, or unordered values enter the report.  JSON is
serialized with sorted keys and finite rounded floats so identical inputs have a
stable byte representation apart from genuine model/runtime nondeterminism.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .qwen35 import from_dynamic, prefill, to_dynamic
from .qwen35_continue import _artifact_on_target, _forward_dynamic
from .qwen35_map import ATTENTION, SLOTS, Qwen35Map, map_state

SCHEMA = "qwen35-mapper-diagnostics-v1"
METRIC_DIGITS = 10
STATE_GROUPS = {
    "attention": ("attn_key", "attn_value"),
    "linear_conv": ("linear_conv_q", "linear_conv_k", "linear_conv_v"),
    "linear_recurrent": ("linear_recurrent",),
}
COLLAPSE_DEFINITION = {
    "minimum_tokens": 8,
    "any_of": {
        "longest_identical_run_at_least": 4,
        "maximum_token_fraction_at_least": 0.5,
        "unique_token_ratio_at_most": 0.25,
        "repeated_bigram_fraction_at_least": 0.75,
    },
}


@dataclass(frozen=True, slots=True)
class PromptCase:
    """One deterministic receiver-tokenized diagnostic prompt."""

    corpus: str
    index: int
    prompt_id: str
    token_ids: tuple[int, ...]
    metadata: Mapping[str, Any]

    def record(self) -> dict[str, Any]:
        return {
            "corpus": self.corpus,
            "index": self.index,
            "prompt_id": self.prompt_id,
            "prompt_tokens": len(self.token_ids),
            "token_ids_sha256": token_ids_digest(self.token_ids),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class ArtifactInput:
    """A named mapper plus immutable provenance used in the report."""

    label: str
    path: Path
    artifact: Qwen35Map
    digest: str
    file_sha256: str

    def record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "path": str(self.path),
            "artifact_digest": self.digest,
            "file_sha256": self.file_sha256,
            "format": self.artifact.format_version,
            "metadata": dict(self.artifact.metadata),
        }


def _number(value: float | int) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"diagnostic metric is not finite: {value}")
    return round(value, METRIC_DIGITS)


def token_ids_digest(ids: Iterable[int]) -> str:
    payload = json.dumps([int(token) for token in ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt_manifest_digest(cases: Sequence[PromptCase]) -> str:
    payload = [case.record() for case in cases]
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def boundary_metrics(receiver_logits: Any, candidate_logits: Any) -> dict[str, Any]:
    """Full-vocabulary KL(receiver || candidate), entropies, and top-1 agreement."""

    import torch

    receiver = receiver_logits.detach().to(dtype=torch.float32).reshape(-1)
    candidate = (
        candidate_logits.detach()
        .to(device=receiver.device, dtype=torch.float32)
        .reshape(-1)
    )
    if receiver.shape != candidate.shape:
        raise ValueError(
            f"boundary vocab shapes differ: receiver {tuple(receiver.shape)}, candidate {tuple(candidate.shape)}"
        )
    receiver_logp = torch.log_softmax(receiver, dim=-1)
    candidate_logp = torch.log_softmax(candidate, dim=-1)
    receiver_p = receiver_logp.exp()
    kl = torch.sum(
        receiver_p * (receiver_logp - candidate_logp), dtype=torch.float64
    ).item()
    receiver_entropy = -torch.sum(
        receiver_p * receiver_logp, dtype=torch.float64
    ).item()
    candidate_p = candidate_logp.exp()
    candidate_entropy = -torch.sum(
        candidate_p * candidate_logp, dtype=torch.float64
    ).item()
    receiver_top = int(receiver.argmax().item())
    candidate_top = int(candidate.argmax().item())
    return {
        "receiver_to_candidate_kl": _number(max(0.0, kl)),
        "receiver_entropy": _number(receiver_entropy),
        "candidate_entropy": _number(candidate_entropy),
        "receiver_top_token": receiver_top,
        "candidate_top_token": candidate_top,
        "top1_agreement": receiver_top == candidate_top,
    }


def logits_entropy(logits: Any) -> float:
    import torch

    values = logits.detach().to(dtype=torch.float32).reshape(-1)
    logp = torch.log_softmax(values, dim=-1)
    return _number(-torch.sum(logp.exp() * logp, dtype=torch.float64).item())


def collapse_metrics(token_ids: Sequence[int]) -> dict[str, Any]:
    """Report transparent greedy repetition statistics and one fixed collapse flag."""

    ids = tuple(int(token) for token in token_ids)
    count = len(ids)
    frequencies = Counter(ids)
    unique_ratio = len(frequencies) / count if count else 0.0
    maximum_fraction = max(frequencies.values(), default=0) / count if count else 0.0
    longest_run = 0
    current_run = 0
    previous = None
    for token in ids:
        current_run = current_run + 1 if token == previous else 1
        longest_run = max(longest_run, current_run)
        previous = token
    bigrams = list(zip(ids, ids[1:]))
    repeated_bigram_fraction = (
        1.0 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    )
    collapsed = count >= COLLAPSE_DEFINITION["minimum_tokens"] and (
        longest_run >= COLLAPSE_DEFINITION["any_of"]["longest_identical_run_at_least"]
        or maximum_fraction
        >= COLLAPSE_DEFINITION["any_of"]["maximum_token_fraction_at_least"]
        or unique_ratio <= COLLAPSE_DEFINITION["any_of"]["unique_token_ratio_at_most"]
        or repeated_bigram_fraction
        >= COLLAPSE_DEFINITION["any_of"]["repeated_bigram_fraction_at_least"]
    )
    return {
        "tokens": count,
        "unique_tokens": len(frequencies),
        "unique_token_ratio": _number(unique_ratio),
        "maximum_token_fraction": _number(maximum_fraction),
        "longest_identical_run": longest_run,
        "repeated_bigram_fraction": _number(repeated_bigram_fraction),
        "collapsed": collapsed,
    }


def greedy_diagnostics(
    model: Any,
    logits: Any,
    cache: Any,
    *,
    position: int,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> dict[str, Any]:
    """Greedily decode while retaining per-step entropy and collapse statistics."""

    import torch

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    generated: list[int] = []
    entropies: list[float] = []
    next_logits = logits
    dynamic = cache
    device = model.get_input_embeddings().weight.device
    stopped_on_eos = False
    for step in range(max_new_tokens):
        entropies.append(logits_entropy(next_logits))
        token_id = int(next_logits.argmax(dim=-1).item())
        generated.append(token_id)
        if eos_token_id is not None and token_id == int(eos_token_id):
            stopped_on_eos = True
            break
        if step + 1 == max_new_tokens:
            break
        token = torch.tensor([[token_id]], device=device, dtype=torch.long)
        next_logits, dynamic = _forward_dynamic(
            model,
            token,
            dynamic,
            start=position + step,
        )
    entropy_summary = {
        "per_step": entropies,
        "mean": _number(sum(entropies) / len(entropies)) if entropies else None,
        "minimum": min(entropies) if entropies else None,
        "maximum": max(entropies) if entropies else None,
    }
    return {
        "token_ids": generated,
        "stopped_on_eos": stopped_on_eos,
        "entropy": entropy_summary,
        "collapse": collapse_metrics(generated),
    }


def _slot_tensor(layer: Any, slot: str, artifact: Qwen35Map) -> Any | None:
    if slot == "attn_key":
        return getattr(layer, "keys", getattr(layer, "key", None))
    if slot == "attn_value":
        return getattr(layer, "values", getattr(layer, "value", None))
    if slot == "linear_recurrent":
        value = getattr(layer, "recurrent_state", None)
        if value is not None:
            return value
        values = getattr(layer, "recurrent_states", None)
        return None if values is None else values[0]
    value = getattr(layer, "conv_state", None)
    if value is None:
        values = getattr(layer, "conv_states", None)
        value = None if values is None else values[0]
    if value is None:
        return None
    q_width = artifact.target_linear_qk_heads * artifact.linear_head_dim
    k_width = q_width
    q, k, v = value.split((q_width, k_width, value.shape[1] - q_width - k_width), dim=1)
    return {"linear_conv_q": q, "linear_conv_k": k, "linear_conv_v": v}[slot]


def _source_slot_tensor(layer: Any, slot: str, artifact: Qwen35Map) -> Any | None:
    if slot in ("attn_key", "attn_value"):
        return _slot_tensor(layer, slot, artifact)
    if slot == "linear_recurrent":
        value = getattr(layer, "recurrent_state", None)
        if value is not None:
            return value
        values = getattr(layer, "recurrent_states", None)
        return None if values is None else values[0]
    value = getattr(layer, "conv_state", None)
    if value is None:
        values = getattr(layer, "conv_states", None)
        value = None if values is None else values[0]
    if value is None:
        return None
    q_width = artifact.source_linear_qk_heads * artifact.linear_head_dim
    k_width = q_width
    q, k, v = value.split((q_width, k_width, value.shape[1] - q_width - k_width), dim=1)
    return {"linear_conv_q": q, "linear_conv_k": k, "linear_conv_v": v}[slot]


def _empty_sums() -> dict[str, float | int]:
    return {
        "squared_error": 0.0,
        "squared_reference": 0.0,
        "squared_candidate": 0.0,
        "dot": 0.0,
        "elements": 0,
        "layers": 0,
    }


def _add_tensor_sums(
    sums: dict[str, float | int],
    candidate: Any,
    reference: Any,
    *,
    chunk_elements: int,
) -> None:
    import torch

    if tuple(candidate.shape) != tuple(reference.shape):
        raise ValueError(
            f"state shapes differ: candidate {tuple(candidate.shape)}, reference {tuple(reference.shape)}"
        )
    left = candidate.detach().reshape(-1)
    right = reference.detach().reshape(-1)
    for start in range(0, left.numel(), chunk_elements):
        c = left[start : start + chunk_elements].to(
            device=right.device, dtype=torch.float32
        )
        r = right[start : start + chunk_elements].to(dtype=torch.float32)
        diff = c - r
        sums["squared_error"] += float(
            torch.sum(diff * diff, dtype=torch.float64).item()
        )
        sums["squared_reference"] += float(torch.sum(r * r, dtype=torch.float64).item())
        sums["squared_candidate"] += float(torch.sum(c * c, dtype=torch.float64).item())
        sums["dot"] += float(torch.sum(c * r, dtype=torch.float64).item())
        sums["elements"] += int(c.numel())
    sums["layers"] += 1


def _finalize_sums(sums: Mapping[str, float | int]) -> dict[str, Any]:
    error = float(sums["squared_error"])
    reference = float(sums["squared_reference"])
    candidate = float(sums["squared_candidate"])
    dot = float(sums["dot"])
    denominator = math.sqrt(reference * candidate)
    return {
        "nrmse": _number(math.sqrt(error / reference)) if reference > 0 else None,
        "cosine": _number(dot / denominator) if denominator > 0 else None,
        "squared_error": _number(error),
        "squared_reference": _number(reference),
        "squared_candidate": _number(candidate),
        "dot": _number(dot),
        "elements": int(sums["elements"]),
        "layers": int(sums["layers"]),
    }


def merge_state_metric_sums(metrics: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    merged = _empty_sums()
    for metric in metrics:
        for key in ("squared_error", "squared_reference", "squared_candidate", "dot"):
            merged[key] += float(metric[key])
        for key in ("elements", "layers"):
            merged[key] += int(metric[key])
    return _finalize_sums(merged)


def state_metrics(
    mapped_state: Any,
    native_state: Any,
    artifact: Qwen35Map,
    *,
    source_state: Any | None = None,
    chunk_elements: int = 1_048_576,
) -> dict[str, Any]:
    """Compare mapped and native receiver states, with feasible source/zero controls."""

    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    mapped_layers = tuple(mapped_state.layers)
    native_layers = tuple(native_state.layers)
    source_layers = tuple(source_state.layers) if source_state is not None else ()
    if (
        len(mapped_layers) != len(native_layers)
        or len(mapped_layers) != artifact.n_target
    ):
        raise ValueError(
            "mapped/native state layer counts do not match the mapper target geometry"
        )

    mapped_sums = {slot: _empty_sums() for slot in SLOTS}
    source_sums = {slot: _empty_sums() for slot in SLOTS}
    source_skipped = Counter()
    for target_index, (mapped_layer, native_layer) in enumerate(
        zip(mapped_layers, native_layers, strict=True)
    ):
        kind = artifact.target_layer_types[target_index]
        slots = (
            ("attn_key", "attn_value")
            if kind == ATTENTION
            else (
                "linear_conv_q",
                "linear_conv_k",
                "linear_conv_v",
                "linear_recurrent",
            )
        )
        for slot in slots:
            mapped_tensor = _slot_tensor(mapped_layer, slot, artifact)
            native_tensor = _slot_tensor(native_layer, slot, artifact)
            if mapped_tensor is None or native_tensor is None:
                raise ValueError(
                    f"target layer {target_index} lacks initialized {slot} state"
                )
            _add_tensor_sums(
                mapped_sums[slot],
                mapped_tensor,
                native_tensor,
                chunk_elements=chunk_elements,
            )

            if source_state is None:
                source_skipped[slot] += 1
                continue
            band = artifact.source_layers[target_index]
            source_index = band[(len(band) - 1) // 2]
            source_tensor = _source_slot_tensor(
                source_layers[source_index], slot, artifact
            )
            if source_tensor is None or tuple(source_tensor.shape) != tuple(
                native_tensor.shape
            ):
                source_skipped[slot] += 1
                continue
            _add_tensor_sums(
                source_sums[slot],
                source_tensor,
                native_tensor,
                chunk_elements=chunk_elements,
            )

    mapped = {
        slot: _finalize_sums(sums)
        for slot, sums in mapped_sums.items()
        if sums["layers"]
    }
    source = {
        slot: {
            "available": bool(source_sums[slot]["layers"]),
            "compared_layers": int(source_sums[slot]["layers"]),
            "skipped_layers": int(source_skipped[slot]),
            "metrics": _finalize_sums(source_sums[slot])
            if source_sums[slot]["layers"]
            else None,
        }
        for slot in mapped
    }
    zero = {
        slot: {
            "nrmse": 1.0 if metric["squared_reference"] > 0 else None,
            "cosine": None,
            "elements": metric["elements"],
            "layers": metric["layers"],
        }
        for slot, metric in mapped.items()
    }
    grouped = {}
    for name, slots in STATE_GROUPS.items():
        present = [mapped[slot] for slot in slots if slot in mapped]
        if present:
            grouped[name] = merge_state_metric_sums(present)
    return {
        "mapped_vs_native": {"slots": mapped, "groups": grouped},
        "source_nearest_vs_native": source,
        "zero_vs_native": zero,
        "source_control_definition": "middle source layer in each artifact band when the raw slot shape matches",
    }


def _try_zero_state(
    target_model: Any,
    final_token: Any,
    *,
    prompt_tokens: int,
    receiver_logits: Any,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> dict[str, Any]:
    """Run the receiver boundary token without prior state, if its runtime permits it."""

    try:
        zero_cache = to_dynamic(target_model, None)
        zero_logits, zero_cache = _forward_dynamic(
            target_model,
            final_token,
            zero_cache,
            start=prompt_tokens - 1,
        )
        return {
            "available": True,
            "boundary": boundary_metrics(receiver_logits, zero_logits),
            "greedy": greedy_diagnostics(
                target_model,
                zero_logits,
                zero_cache,
                position=prompt_tokens,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
            ),
        }
    except (RuntimeError, ValueError, TypeError, IndexError, KeyError) as exc:
        return {
            "available": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def evaluate_prompt(
    source_model: Any,
    target_model: Any,
    tokenizer: Any,
    artifacts: Sequence[ArtifactInput],
    case: PromptCase,
    *,
    native_tail_tokens: Sequence[int],
    max_new_tokens: int,
    source_chunk: int | None = None,
    target_chunk: int | None = None,
    compute_dtype: Any | None = None,
    state_chunk_elements: int = 1_048_576,
) -> dict[str, Any]:
    """Evaluate all controls and artifacts for one already-tokenized prompt."""

    import torch

    ids = torch.tensor([case.token_ids], dtype=torch.long)
    prompt_tokens = int(ids.shape[1])
    if prompt_tokens < 2:
        raise ValueError(f"prompt {case.prompt_id} needs at least two tokens")
    requested_tails = tuple(sorted(set(int(value) for value in native_tail_tokens)))
    if not requested_tails or requested_tails[0] < 1:
        raise ValueError(f"native tail lengths must be positive, got {requested_tails}")
    tails = tuple(value for value in requested_tails if value < prompt_tokens)
    if not tails:
        raise ValueError(
            f"prompt {case.prompt_id} has {prompt_tokens} tokens, shorter than every requested native tail"
        )
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    receiver_logits, receiver_state = prefill(target_model, ids, chunk=target_chunk)
    source_logits, source_full_state = prefill(source_model, ids, chunk=source_chunk)
    native_target = {
        "boundary": boundary_metrics(receiver_logits, receiver_logits),
        "greedy": greedy_diagnostics(
            target_model,
            receiver_logits,
            to_dynamic(target_model, receiver_state),
            position=prompt_tokens,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        ),
    }
    source_control = {
        "boundary": boundary_metrics(receiver_logits, source_logits),
        "greedy": greedy_diagnostics(
            source_model,
            source_logits,
            to_dynamic(source_model, source_full_state),
            position=prompt_tokens,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        ),
    }
    zero_control = _try_zero_state(
        target_model,
        ids[:, -1:],
        prompt_tokens=prompt_tokens,
        receiver_logits=receiver_logits,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )

    source_prefixes: dict[int, Any] = {}
    target_prefixes: dict[int, Any] = {}
    for tail in tails:
        split = prompt_tokens - tail
        _logits, source_prefixes[tail] = prefill(
            source_model, ids[:, :split], chunk=source_chunk
        )
        _logits, target_prefixes[tail] = prefill(
            target_model, ids[:, :split], chunk=target_chunk
        )

    artifact_rows = []
    for item in sorted(artifacts, key=lambda value: value.label):
        artifact = _artifact_on_target(item.artifact, target_model)
        variants = []
        for tail in tails:
            split = prompt_tokens - tail
            target_cache = to_dynamic(target_model, None)
            map_state(
                artifact,
                source_prefixes[tail],
                target_cache,
                device=target_model.get_input_embeddings().weight.device,
                dtype=target_model.get_input_embeddings().weight.dtype,
                compute_dtype=compute_dtype,
            )
            reconstruction = state_metrics(
                from_dynamic(target_cache),
                target_prefixes[tail],
                artifact,
                source_state=source_prefixes[tail],
                chunk_elements=state_chunk_elements,
            )
            mapped_logits, target_cache = _forward_dynamic(
                target_model,
                ids[:, split:],
                target_cache,
                start=split,
                chunk=target_chunk,
            )
            variants.append(
                {
                    "native_tail_tokens": tail,
                    "mapped_prefix_tokens": split,
                    "receiver_replay_tokens": tail,
                    "boundary": boundary_metrics(receiver_logits, mapped_logits),
                    "state_at_mapping_boundary": reconstruction,
                    "greedy": greedy_diagnostics(
                        target_model,
                        mapped_logits,
                        target_cache,
                        position=prompt_tokens,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=eos_token_id,
                    ),
                }
            )
        artifact_rows.append(
            {
                "label": item.label,
                "artifact_digest": item.digest,
                "native_tail_variants": variants,
            }
        )
    return {
        "prompt": case.record(),
        "requested_native_tail_tokens": list(requested_tails),
        "skipped_native_tail_tokens": [
            value for value in requested_tails if value >= prompt_tokens
        ],
        "controls": {
            "native_target": native_target,
            "source": source_control,
            "zero_state": zero_control,
        },
        "artifacts": artifact_rows,
    }


def load_heldout_prompt_cases(
    tokenizer: Any,
    *,
    generic_prompts: int,
    generic_prefix_tokens: Sequence[int],
    generic_draw_tokens: int,
    selfstudy_prompts: int,
) -> list[PromptCase]:
    """Load the canonical held-out splits with the receiver tokenizer.

    Generic-mix uses the canonical 200 training documents followed by up to 32
    selection documents.  Documents are selected at ``generic_draw_tokens`` and
    sliced to each requested prefix length, preserving the same held-out document
    identities across 1k/8k/32k diagnostics.  Generic-selfstudy uses the first up
    to 100 rows, exactly the stage-2 held-out split, plus the Qwen assistant tail.
    """

    if not 0 <= generic_prompts <= 32:
        raise ValueError("generic_prompts must be between 0 and 32")
    if not 0 <= selfstudy_prompts <= 100:
        raise ValueError("selfstudy_prompts must be between 0 and 100")
    lengths = tuple(sorted(set(int(value) for value in generic_prefix_tokens)))
    if generic_prompts and (
        not lengths or lengths[0] < 2 or lengths[-1] > generic_draw_tokens
    ):
        raise ValueError(
            "generic prefix lengths must be >=2 and <= generic_draw_tokens when generic prompts are enabled"
        )

    cases: list[PromptCase] = []
    if generic_prompts:
        from .calibration import CalibrationSpec, select_calibration_tokens
        from .domain import pin

        spec = CalibrationSpec(
            train_sequences=200,
            selection_prompts=generic_prompts,
            sequence_length=generic_draw_tokens,
            capture_stride=16,
            scan_limit=160_000,
            dataset=pin("generic-mix"),
            namespace="qwen3-kv-transfer-v1",
        )
        _train, heldout = select_calibration_tokens(spec, tokenizer)
        for index, row in enumerate(heldout):
            for length in lengths:
                tokens = tuple(int(token) for token in row[:length])
                cases.append(
                    PromptCase(
                        corpus="generic-mix",
                        index=index,
                        prompt_id=f"generic-mix:heldout-{index:03d}:L{length}",
                        token_ids=tokens,
                        metadata={
                            "heldout_split": "after_200_training_documents",
                            "prefix_tokens": length,
                            "draw_tokens": generic_draw_tokens,
                            "calibration_key": spec.key(),
                            "dataset_revision": spec.dataset.revision,
                        },
                    )
                )

    if selfstudy_prompts:
        from .reasoning_corpus import TAIL, selfstudy_rows

        rows = selfstudy_rows("generic-selfstudy", selfstudy_prompts, None)
        tail = tokenizer.encode(TAIL, add_special_tokens=False)
        for index, row in enumerate(rows):
            tokens = tuple(
                int(token)
                for token in tokenizer.encode(row["prefix"], add_special_tokens=False)
                + tail
            )
            cases.append(
                PromptCase(
                    corpus="generic-selfstudy",
                    index=index,
                    prompt_id=str(row.get("id", f"generic-selfstudy:{index:03d}")),
                    token_ids=tokens,
                    metadata={
                        "heldout_split": "first_100_rows",
                        "family": row.get("family"),
                        "source": row.get("source"),
                        "thinking": row.get("thinking"),
                    },
                )
            )
    return sorted(
        cases,
        key=lambda case: (case.corpus, case.index, len(case.token_ids), case.prompt_id),
    )


def _mean(values: Iterable[float]) -> float | None:
    finite = [float(value) for value in values]
    return _number(sum(finite) / len(finite)) if finite else None


def summarize_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate behavior and pooled reconstruction metrics by artifact/tail/corpus."""

    controls: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    artifacts: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {}
    for row in results:
        corpus = str(row["prompt"]["corpus"])
        for name, control in row["controls"].items():
            if control.get("available", True):
                controls.setdefault((name, corpus), []).append(control)
        for artifact in row["artifacts"]:
            for variant in artifact["native_tail_variants"]:
                key = (artifact["label"], int(variant["native_tail_tokens"]), corpus)
                artifacts.setdefault(key, []).append(variant)

    control_rows = []
    for (name, corpus), rows in sorted(controls.items()):
        control_rows.append(
            {
                "control": name,
                "corpus": corpus,
                "prompts": len(rows),
                "mean_boundary_kl": _mean(
                    row["boundary"]["receiver_to_candidate_kl"] for row in rows
                ),
                "mean_greedy_entropy": _mean(
                    row["greedy"]["entropy"]["mean"]
                    for row in rows
                    if row["greedy"]["entropy"]["mean"] is not None
                ),
                "collapsed_prompts": sum(
                    bool(row["greedy"]["collapse"]["collapsed"]) for row in rows
                ),
            }
        )

    artifact_rows = []
    for (label, tail, corpus), rows in sorted(artifacts.items()):
        slots: dict[str, list[Mapping[str, Any]]] = {}
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            state = row["state_at_mapping_boundary"]["mapped_vs_native"]
            for name, metric in state["slots"].items():
                slots.setdefault(name, []).append(metric)
            for name, metric in state["groups"].items():
                groups.setdefault(name, []).append(metric)
        artifact_rows.append(
            {
                "label": label,
                "native_tail_tokens": tail,
                "corpus": corpus,
                "prompts": len(rows),
                "mean_boundary_kl": _mean(
                    row["boundary"]["receiver_to_candidate_kl"] for row in rows
                ),
                "mean_greedy_entropy": _mean(
                    row["greedy"]["entropy"]["mean"]
                    for row in rows
                    if row["greedy"]["entropy"]["mean"] is not None
                ),
                "collapsed_prompts": sum(
                    bool(row["greedy"]["collapse"]["collapsed"]) for row in rows
                ),
                "state_slots": {
                    name: merge_state_metric_sums(metrics)
                    for name, metrics in sorted(slots.items())
                },
                "state_groups": {
                    name: merge_state_metric_sums(metrics)
                    for name, metrics in sorted(groups.items())
                },
            }
        )
    return {"controls": control_rows, "artifacts": artifact_rows}


def canonical_json(report: Mapping[str, Any]) -> str:
    """Canonical human-readable JSON bytes used by the CLI and tests."""

    return (
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


def write_json(path: str | Path, report: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(canonical_json(report), encoding="utf-8")
    temporary.replace(destination)


__all__ = [
    "ArtifactInput",
    "COLLAPSE_DEFINITION",
    "PromptCase",
    "SCHEMA",
    "boundary_metrics",
    "canonical_json",
    "collapse_metrics",
    "evaluate_prompt",
    "file_sha256",
    "greedy_diagnostics",
    "load_heldout_prompt_cases",
    "merge_state_metric_sums",
    "prompt_manifest_digest",
    "state_metrics",
    "summarize_results",
    "token_ids_digest",
    "write_json",
]
