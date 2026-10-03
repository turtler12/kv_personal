"""Model-agnostic runtime measurements for the counterfactual logit diagnostic."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


ROW_SCHEMA = "counterfactual-logit-measurement/v2"
PRIMARY_ARMS = frozenset({"split_native", "mapped", "source_zero"})
AUXILIARY_ARMS = frozenset({"full_native", "zero_target", "no_context"})
ALL_ARMS = PRIMARY_ARMS | AUXILIARY_ARMS
PRIMARY_EOS_ID = 32007
GENERATION_STOP_IDS = (32007, 32001, 32000)
ACCEPTED_STOP_IDS = frozenset({32007, 32001})
MAX_NEW_TOKENS = 32


def token_ids_sha256(ids: Sequence[int]) -> str:
    payload = json.dumps(list(ids), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _new_id(label: str) -> str:
    return f"{label}-{uuid.uuid4().hex}"


def _cache_length(cache: Any | None) -> int:
    if cache is None:
        return 0
    get_seq_length = getattr(cache, "get_seq_length", None)
    if not callable(get_seq_length):
        raise TypeError("cache lacks get_seq_length()")
    length = get_seq_length()
    if not isinstance(length, int) or isinstance(length, bool):
        raise TypeError("cache sequence length must be an integer")
    return length


def _output_value(output: Any, name: str) -> Any:
    if isinstance(output, Mapping):
        return output.get(name)
    return getattr(output, name, None)


@dataclass
class _ObservedCall:
    input_ids: list[int]
    cache_present_before: bool
    cache_length_before: int
    cache_present_after: bool = False
    cache_length_after: int = 0


class _ForwardObserver:
    def __init__(self, model: torch.nn.Module) -> None:
        self.calls: list[_ObservedCall] = []
        self._pre = model.register_forward_pre_hook(self._before, with_kwargs=True)
        self._post = model.register_forward_hook(self._after, with_kwargs=True)

    def _before(
        self, _module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("runtime calls require input_ids shaped [1, sequence]")
        cache = kwargs.get("past_key_values")
        self.calls.append(
            _ObservedCall(
                input_ids=[int(value) for value in input_ids.detach().cpu()[0].tolist()],
                cache_present_before=cache is not None,
                cache_length_before=_cache_length(cache),
            )
        )

    def _after(
        self,
        _module: torch.nn.Module,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not self.calls:
            raise RuntimeError("forward post-hook ran without a pre-hook observation")
        cache = _output_value(output, "past_key_values")
        self.calls[-1].cache_present_after = cache is not None
        self.calls[-1].cache_length_after = _cache_length(cache)

    def close(self) -> None:
        self._pre.remove()
        self._post.remove()


def _device(runtime: Any) -> torch.device:
    return torch.device(getattr(runtime, "device", "cpu"))


def _forward(
    runtime: Any, ids: Sequence[int], cache: Any | None, *, logits_to_keep: int
) -> Any:
    tensor = torch.tensor([list(ids)], dtype=torch.long, device=_device(runtime))
    kwargs: dict[str, Any] = {
        "input_ids": tensor,
        "use_cache": True,
        "logits_to_keep": logits_to_keep,
        "return_dict": True,
    }
    if cache is not None:
        kwargs["past_key_values"] = cache
    return runtime.model(**kwargs)


def _execution_trace(
    observer: _ForwardObserver,
    *,
    arm: str,
    prefix_ids: Sequence[int],
    initial_cache_length: int,
) -> dict[str, Any]:
    if not observer.calls:
        raise RuntimeError("physical execution made no observed model calls")
    source_only = arm in {"mapped", "source_zero"}
    forwarded = 0
    if arm == "full_native" and observer.calls[0].input_ids[: len(prefix_ids)] == list(prefix_ids):
        forwarded = len(prefix_ids)
    forward_calls = [
        {
            "call_index": index,
            "input_ids": call.input_ids,
            "input_sha256": token_ids_sha256(call.input_ids),
            "cache_present_before": call.cache_present_before,
            "cache_present_after": call.cache_present_after,
            "prefix_tokens_forwarded": forwarded if index == 0 else 0,
            "source_only": source_only,
            "cache_length_before": call.cache_length_before,
            "cache_length_after": call.cache_length_after,
        }
        for index, call in enumerate(observer.calls)
    ]
    return {
        "trace_id": _new_id("trace"),
        "source_only": source_only,
        "cache_present": observer.calls[0].cache_present_before,
        "prefix_tokens_forwarded": forwarded,
        "used_native_prefix": forwarded > 0,
        "generated_native_prefix": forwarded > 0,
        "initial_cache_length": initial_cache_length,
        "forward_calls": forward_calls,
    }


def _fresh_cache(
    runtime: Any, cache_artifact: Any | None
) -> tuple[str, Any | None, Mapping[str, Any] | None]:
    if cache_artifact is None:
        return _new_id("fresh-cache"), None, None
    fresh_id, cache = cache_artifact.new_cache(device=str(_device(runtime)))
    if not isinstance(fresh_id, str) or not fresh_id:
        raise ValueError("cache factory returned an invalid fresh instance ID")
    cache_artifact.verify_instance_prefix(cache)
    return fresh_id, cache, cache_artifact.cache_snapshot(cache)


def _cleanup(runtime: Any) -> None:
    callback = getattr(runtime, "cleanup_callback", None)
    if callback is not None:
        if not callable(callback):
            raise TypeError("runtime.cleanup_callback must be callable")
        callback()


def _teacher_score_impl(
    runtime: Any,
    *,
    arm: str,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    content_ids: Sequence[int],
    cache_artifact: Any | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = [*map(int, content_ids), PRIMARY_EOS_ID]
    forwarded = [*map(int, suffix_ids), *map(int, content_ids)]
    if arm == "full_native":
        forwarded = [*map(int, prefix_ids), *forwarded]
    fresh_id, cache, cache_before = _fresh_cache(runtime, cache_artifact)
    initial_cache_length = _cache_length(cache)
    observer = _ForwardObserver(runtime.model)
    try:
        output = _forward(runtime, forwarded, cache, logits_to_keep=len(labels))
    finally:
        observer.close()
    final_cache = _output_value(output, "past_key_values")
    if final_cache is None:
        raise ValueError("teacher forward did not return a cache")
    logits = _output_value(output, "logits")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise ValueError("teacher forward did not return [batch, sequence, vocab] logits")
    if logits.shape[1] < len(labels):
        raise ValueError("teacher forward returned too few causal logits")
    selected_logits = logits[:, -len(labels) :, :].float()
    label_tensor = torch.tensor(labels, dtype=torch.long, device=selected_logits.device)
    token_logps_tensor = torch.log_softmax(selected_logits[0], dim=-1).gather(
        -1, label_tensor[:, None]
    )[:, 0]
    token_logps = [float(value) for value in token_logps_tensor.detach().cpu().tolist()]
    total = math.fsum(token_logps)
    instance_id = _new_id("teacher")
    score = {
        "instance_id": instance_id,
        "content_ids": [int(value) for value in content_ids],
        "ids": labels,
        "content_count": len(content_ids),
        "total_count": len(labels),
        "token_logps": token_logps,
        "sum_logp": total,
        "mean_logp": total / len(labels),
        "ids_sha256": token_ids_sha256(labels),
    }
    execution: dict[str, Any] = {
        "instance_id": instance_id,
        "fresh_cache_id": fresh_id,
        "trace": _execution_trace(
            observer,
            arm=arm,
            prefix_ids=prefix_ids,
            initial_cache_length=initial_cache_length,
        ),
    }
    if cache_artifact is not None:
        cache_artifact.verify_instance_prefix(final_cache)
        execution["cache_evidence"] = cache_artifact.evidence(final_cache, cache_before)
    return score, execution


def _teacher_score(
    runtime: Any,
    *,
    arm: str,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    content_ids: Sequence[int],
    cache_artifact: Any | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        return _teacher_score_impl(
            runtime,
            arm=arm,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            content_ids=content_ids,
            cache_artifact=cache_artifact,
        )
    finally:
        _cleanup(runtime)


def _greedy_generation_impl(
    runtime: Any,
    *,
    arm: str,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    expected_content: Sequence[int],
    cache_artifact: Any | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    initial = [int(value) for value in suffix_ids]
    if arm == "full_native":
        initial = [*map(int, prefix_ids), *initial]
    fresh_id, cache, cache_before = _fresh_cache(runtime, cache_artifact)
    initial_cache_length = _cache_length(cache)
    observer = _ForwardObserver(runtime.model)
    content: list[int] = []
    stop: int | None = None
    try:
        next_input = initial
        for _ in range(MAX_NEW_TOKENS):
            output = _forward(runtime, next_input, cache, logits_to_keep=1)
            logits = _output_value(output, "logits")
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise ValueError("generation forward did not return logits")
            cache = _output_value(output, "past_key_values")
            if cache is None:
                raise ValueError("generation forward did not return a cache")
            token = int(torch.argmax(logits[0, -1].float()).item())
            if token in GENERATION_STOP_IDS:
                stop = token
                break
            content.append(token)
            next_input = [token]
    finally:
        observer.close()
    instance_id = _new_id("generation")
    generation = {
        "instance_id": instance_id,
        "content_ids": content,
        "content_sha256": token_ids_sha256(content),
        "actual_stop_token_id": stop,
        "recorded_exact": content == list(expected_content),
        "recorded_eos": stop in ACCEPTED_STOP_IDS,
    }
    execution: dict[str, Any] = {
        "instance_id": instance_id,
        "fresh_cache_id": fresh_id,
        "trace": _execution_trace(
            observer,
            arm=arm,
            prefix_ids=prefix_ids,
            initial_cache_length=initial_cache_length,
        ),
    }
    if cache_artifact is not None:
        cache_artifact.verify_instance_prefix(cache)
        execution["cache_evidence"] = cache_artifact.evidence(cache, cache_before)
    return generation, execution


def _greedy_generation(
    runtime: Any,
    *,
    arm: str,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    expected_content: Sequence[int],
    cache_artifact: Any | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        return _greedy_generation_impl(
            runtime,
            arm=arm,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            expected_content=expected_content,
            cache_artifact=cache_artifact,
        )
    finally:
        _cleanup(runtime)


def _cache_descriptor(cache_artifact: Any | None) -> dict[str, str] | None:
    if cache_artifact is None:
        return None
    full_descriptor = dict(cache_artifact.descriptor)
    required = {"artifact_id", "artifact_sha256", "prefix_sha256"}
    if not required.issubset(full_descriptor) or not all(
        isinstance(full_descriptor[key], str) for key in required
    ):
        raise ValueError("cache artifact descriptor does not match scorer contract")
    return {key: full_descriptor[key] for key in required}


def _validate_artifact_for_row(
    runtime: Any,
    cache_artifact: Any,
    token_case: Mapping[str, Any],
    arm: str,
    variant: str,
) -> dict[str, Any]:
    provenance = dict(cache_artifact.provenance)
    target_geometry = token_case["geometry"][variant]["target"]
    expected = {
        "case_id": str(token_case["case_id"]),
        "variant": variant,
        "kind": arm,
        "target_identity": str(getattr(runtime, "identity", "")),
        "geometry_sha256": str(target_geometry["geometry_sha256"]),
        "prefix_ids_sha256": token_ids_sha256(target_geometry["prefix_ids"]),
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"cache artifact provenance mismatch for {key}")
    return provenance


def _extract_pairs(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    legacy = cache.to_legacy_cache()
    pairs = [(key.detach(), value.detach()) for key, value in legacy]
    if not pairs:
        raise ValueError("native prefill returned an empty cache")
    return pairs


def _capture_native_impl(
    runtime: Any,
    prefix_ids: Sequence[int],
    artifact_id: str,
    case_id: str,
    variant: str,
    geometry_sha256: str,
) -> tuple[Any, dict[str, Any]]:
    if not prefix_ids:
        raise ValueError("native capture requires a non-empty prefix")
    observer = _ForwardObserver(runtime.model)
    try:
        output = _forward(runtime, prefix_ids, None, logits_to_keep=1)
    finally:
        observer.close()
    cache = _output_value(output, "past_key_values")
    if cache is None:
        raise ValueError("native prefill did not return a cache")
    from runtime_cache import CacheArtifact

    artifact = CacheArtifact.from_pairs(
        _extract_pairs(cache),
        artifact_id=artifact_id,
        provenance={
            "case_id": case_id,
            "variant": variant,
            "kind": "split_native",
            "target_identity": str(getattr(runtime, "identity", "")),
            "geometry_sha256": geometry_sha256,
            "prefix_ids_sha256": token_ids_sha256(prefix_ids),
            "derivation": {
                "method": "native-prefill-kv",
                "model_artifacts_sha256": str(
                    getattr(runtime, "model_artifacts_sha256", "")
                ),
            },
        },
    )
    trace = _execution_trace(
        observer, arm="full_native", prefix_ids=prefix_ids, initial_cache_length=0
    )
    descriptor = dict(artifact.descriptor)
    trace["produced_artifact"] = {
        key: descriptor[key]
        for key in ("artifact_id", "artifact_sha256", "prefix_sha256")
    }
    return artifact, trace


def capture_native(
    runtime: Any,
    prefix_ids: Sequence[int],
    artifact_id: str,
    case_id: str,
    variant: str,
    geometry_sha256: str,
) -> tuple[Any, dict[str, Any]]:
    """Capture one immutable native-prefix artifact and its observed prefill trace."""

    try:
        return _capture_native_impl(
            runtime,
            prefix_ids,
            artifact_id,
            case_id,
            variant,
            geometry_sha256,
        )
    finally:
        _cleanup(runtime)


def measure_row(
    runtime: Any,
    token_case: Mapping[str, Any],
    arm: str,
    variant: str,
    cache_artifact: Any | None = None,
    native_prefill_trace: Mapping[str, Any] | None = None,
    perturbation_norms: Mapping[str, Any] | None = None,
    intervention: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure one scorer-compatible physical row using three fresh executions."""

    if arm not in ALL_ARMS or variant not in {"original", "counterfactual"}:
        raise ValueError("invalid arm or variant")
    cached = arm in {"split_native", "mapped", "source_zero", "zero_target"}
    if cached != (cache_artifact is not None):
        raise ValueError("cache artifact presence does not match arm")
    if (arm == "split_native") != (native_prefill_trace is not None):
        raise ValueError("native prefill trace presence does not match arm")
    if arm in PRIMARY_ARMS and perturbation_norms is None:
        raise ValueError("primary rows require perturbation norms")
    if arm in AUXILIARY_ARMS and perturbation_norms is not None:
        raise ValueError("auxiliary rows cannot carry primary perturbation norms")
    controlled = arm in {"source_zero", "zero_target"}
    if controlled != (intervention is not None):
        raise ValueError("intervention evidence presence does not match arm")

    geometry = token_case["geometry"][variant]
    cache_provenance = (
        _validate_artifact_for_row(runtime, cache_artifact, token_case, arm, variant)
        if cache_artifact is not None
        else None
    )
    prefix_ids = [int(value) for value in geometry["target"]["prefix_ids"]]
    suffix_record = token_case["no_context_suffix"] if arm == "no_context" else token_case["suffix"]
    suffix_ids = [int(value) for value in suffix_record["ids"]]
    teacher_scores: dict[str, Any] = {}
    executions: dict[str, Any] = {}
    for teacher in ("original", "counterfactual"):
        score, execution = _teacher_score(
            runtime,
            arm=arm,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            content_ids=token_case["gold"][teacher]["content_ids"],
            cache_artifact=cache_artifact,
        )
        teacher_scores[teacher] = score
        executions[f"teacher-{teacher}"] = execution
    expected_content = token_case["gold"][variant]["content_ids"]
    generation, generation_execution = _greedy_generation(
        runtime,
        arm=arm,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
        expected_content=expected_content,
        cache_artifact=cache_artifact,
    )
    executions["generation"] = generation_execution
    inventory = "primary" if arm in PRIMARY_ARMS else "auxiliary"
    row: dict[str, Any] = {
        "schema": ROW_SCHEMA,
        "inventory": inventory,
        "case_id": str(token_case["case_id"]),
        "arm": arm,
        "variant": variant,
        "category": str(token_case["category"]),
        "suffix": dict(suffix_record),
        "geometry": geometry,
        "teacher_scores": teacher_scores,
        "generation": generation,
        "executions": executions,
        "row_cache_artifact": _cache_descriptor(cache_artifact),
        "cache_provenance": cache_provenance,
        "native_prefill_trace": dict(native_prefill_trace) if native_prefill_trace is not None else None,
        "perturbation_norms": dict(perturbation_norms) if perturbation_norms is not None else None,
        "source_zero_intervention": dict(intervention) if arm == "source_zero" and intervention is not None else None,
        "zero_target_intervention": dict(intervention) if arm == "zero_target" and intervention is not None else None,
        "runtime_provenance": {
            "model_identity": str(getattr(runtime, "identity", "unknown")),
            "source_identity": str(getattr(runtime, "source_identity", "unknown")),
            "model_artifacts_sha256": str(getattr(runtime, "model_artifacts_sha256", "unknown")),
            "checkpoint_sha256": str(getattr(runtime, "checkpoint_sha256", "unknown")),
            "device": str(_device(runtime)),
            "process_id": os.getpid(),
            "runtime_measure_sha256": file_sha256(Path(__file__).resolve()),
            "process_artifact_id": str(
                getattr(runtime, "process_artifact_id", "unbound")
            ),
            "process_artifact_sha256": str(
                getattr(runtime, "process_artifact_sha256", "unbound")
            ),
        },
    }
    validator = importlib.import_module("runtime_validate").validate_runtime_row
    validator(row, token_case)
    return row


__all__ = ["capture_native", "measure_row", "token_ids_sha256"]
