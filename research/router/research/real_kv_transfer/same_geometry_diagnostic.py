"""Same-geometry Qwen causal-LM cache-injection diagnostics.

The runner is deliberately device agnostic.  It loads immutable model pins through
:mod:`real_kv_transfer.modeling`, but leaves device placement to that utility.  CPU
fakes can therefore exercise the complete cache and decoding protocol without a GPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence

from .cache_adapter import create_cache, is_dynamic_cache, to_legacy_cache
from .modeling import LoadedCheckpoint, PinnedCheckpoint, infer_model_shape, load_pinned_checkpoint

SCHEMA_VERSION = "same-geometry-qwen-cache-diagnostic/v1"


@dataclass(frozen=True, slots=True)
class DiagnosticOptions:
    """Bounded decoding controls for one diagnostic run."""

    alphas: tuple[float, ...] = (0.25, 0.5, 0.75)
    teacher_forced_tokens: int = 8
    greedy_tokens: int = 16

    def __post_init__(self) -> None:
        if self.teacher_forced_tokens < 0 or self.greedy_tokens < 0:
            raise ValueError("decode token counts must be non-negative")
        if any(not 0.0 <= alpha <= 1.0 for alpha in self.alphas):
            raise ValueError("alphas must be in [0, 1]")


def run_same_geometry_diagnostic(
    source_pin: PinnedCheckpoint,
    target_pin: PinnedCheckpoint,
    prompts: str | Sequence[str],
    *,
    options: DiagnosticOptions = DiagnosticOptions(),
    loader: Callable[..., LoadedCheckpoint] = load_pinned_checkpoint,
    loader_kwargs: Mapping[str, Any] | None = None,
    source_loader_kwargs: Mapping[str, Any] | None = None,
    target_loader_kwargs: Mapping[str, Any] | None = None,
    clock: Callable[[], float] = perf_counter,
) -> dict[str, Any]:
    """Load pinned models and diagnose direct same-geometry cache injection.

    Each prompt is tokenized with the target tokenizer, which must produce the same
    token IDs under the source tokenizer.  Both models prefill ``prompt[:-1]`` and
    consume the final prompt token as the boundary.  Every model invocation receives
    explicit ``position_ids`` and ``cache_position``.
    """

    import torch

    common_kwargs = dict(loader_kwargs or {})
    source_kwargs = common_kwargs | dict(source_loader_kwargs or {})
    target_kwargs = common_kwargs | dict(target_loader_kwargs or {})
    source = loader(source_pin, **source_kwargs)
    target = loader(target_pin, **target_kwargs)
    _validate_same_geometry(source, target)
    prompt_list = (prompts,) if isinstance(prompts, str) else tuple(prompts)
    if not prompt_list:
        raise ValueError("at least one prompt is required")

    rows = []
    for prompt in prompt_list:
        source_ids = _encode(source.tokenizer, prompt, torch)
        target_ids = _encode(target.tokenizer, prompt, torch)
        if not torch.equal(source_ids.cpu(), target_ids.cpu()):
            raise ValueError("source and target tokenizers produced different prompt token IDs")
        if target_ids.shape[1] < 2:
            raise ValueError("prompt must contain at least two tokens")
        with torch.inference_mode():
            rows.append(_run_prompt(source, target, prompt, target_ids, options, clock, torch))
    return {
        "schema_version": SCHEMA_VERSION,
        "source": asdict(source_pin),
        "target": asdict(target_pin),
        "options": asdict(options),
        "prompts": rows,
    }


def _run_prompt(source: LoadedCheckpoint, target: LoadedCheckpoint, prompt: str, ids: Any,
                options: DiagnosticOptions, clock: Callable[[], float], torch: Any) -> dict[str, Any]:
    prefix, boundary = ids[:, :-1], ids[:, -1:]
    source_device, target_device = _device(source.model, torch), _device(target.model, torch)
    source_prefix, target_prefix = prefix.to(source_device), prefix.to(target_device)

    source_prefill, source_ms = _timed_prefill(source.model, source_prefix, clock, torch)
    target_prefill, target_ms = _timed_prefill(target.model, target_prefix, clock, torch)
    source_cache, target_cache = source_prefill.past_key_values, target_prefill.past_key_values
    cache_metrics = _cache_metrics(target_cache, source_cache, torch)

    arms: dict[str, object] = {
        "target_native": target_cache,
        "target_exact_clone": _clone_cache(target_cache),
        "source_direct": _clone_cache(source_cache, like=target_cache),
        "k_source_v_native": _hybrid_cache(source_cache, target_cache, source_k=True),
        "k_native_v_source": _hybrid_cache(source_cache, target_cache, source_k=False),
    }
    for alpha in options.alphas:
        arms[f"alpha_{alpha:g}"] = _interpolate_cache(target_cache, source_cache, alpha)

    native = _evaluate_arm(target.model, arms["target_native"], boundary.to(target_device),
                           options, clock, torch, reference=None)
    results = {"target_native": native}
    for name, cache in arms.items():
        if name == "target_native":
            continue
        results[name] = _evaluate_arm(target.model, cache, boundary.to(target_device),
                                      options, clock, torch, reference=native)
    return {
        "prompt": prompt,
        "token_count": int(ids.shape[1]),
        "prefill_ms": {"source": source_ms, "target": target_ms},
        "cache_metrics": cache_metrics,
        "arms": results,
    }


def _evaluate_arm(model: Any, prefix_cache: object, boundary: Any, options: DiagnosticOptions,
                  clock: Callable[[], float], torch: Any, reference: Mapping[str, Any] | None) -> dict[str, Any]:
    # Independent clones are essential because DynamicCache is mutated by decoding.
    boundary_out, boundary_ms = _timed_step(model, boundary, _clone_cache(prefix_cache), 0, clock, torch)
    boundary_logits = boundary_out.logits[:, -1, :].detach()
    teacher_tokens = [] if reference is None else list(reference["teacher_tokens"])
    if reference is None:
        cache = boundary_out.past_key_values
        token = boundary_logits.argmax(-1, keepdim=True)
        for offset in range(options.teacher_forced_tokens):
            teacher_tokens.append(int(token.item()))
            if offset + 1 < options.teacher_forced_tokens:
                out = _step(model, token, cache, int(boundary.shape[1] + _cache_length(prefix_cache) + offset), torch)
                cache, token = out.past_key_values, out.logits[:, -1, :].argmax(-1, keepdim=True)

    agreement, teacher_ms = _teacher_agreement(
        model, prefix_cache, boundary, teacher_tokens, clock, torch
    )
    greedy, greedy_ms = _greedy(model, prefix_cache, boundary, options.greedy_tokens, clock, torch)
    row: dict[str, Any] = {
        "boundary_ms": boundary_ms,
        "teacher_forced_ms": teacher_ms,
        "greedy_ms": greedy_ms,
        "teacher_tokens": teacher_tokens,
        "teacher_forced_agreement": agreement,
        "greedy_tokens": greedy,
    }
    if reference is None:
        row["boundary"] = _logit_metrics(boundary_logits, boundary_logits, torch)
        row["greedy_common_prefix"] = len(greedy)
        row["greedy_exact"] = True
    else:
        row["boundary"] = _logit_metrics(reference["_boundary_logits"], boundary_logits, torch)
        common = _common_prefix(reference["greedy_tokens"], greedy)
        row["greedy_common_prefix"] = common
        row["greedy_exact"] = greedy == reference["greedy_tokens"]
    row["_boundary_logits"] = boundary_logits
    return row


def _teacher_agreement(model: Any, cache: object, boundary: Any, tokens: Sequence[int],
                       clock: Callable[[], float], torch: Any) -> tuple[float, float]:
    start = clock()
    out = _step(model, boundary, _clone_cache(cache), _cache_length(cache), torch)
    predictions = []
    current_cache = out.past_key_values
    logits = out.logits[:, -1, :]
    for index, token_id in enumerate(tokens):
        predictions.append(int(logits.argmax(-1).item()) == token_id)
        if index + 1 < len(tokens):
            token = torch.tensor([[token_id]], device=boundary.device, dtype=torch.long)
            out = _step(model, token, current_cache, _cache_length(cache) + 1 + index, torch)
            current_cache, logits = out.past_key_values, out.logits[:, -1, :]
    elapsed = (clock() - start) * 1000.0
    return (sum(predictions) / len(predictions) if predictions else 1.0), elapsed


def _greedy(model: Any, cache: object, boundary: Any, count: int, clock: Callable[[], float],
            torch: Any) -> tuple[list[int], float]:
    start = clock()
    out = _step(model, boundary, _clone_cache(cache), _cache_length(cache), torch)
    result: list[int] = []
    current_cache, logits = out.past_key_values, out.logits[:, -1, :]
    for index in range(count):
        token = logits.argmax(-1, keepdim=True)
        result.append(int(token.item()))
        if index + 1 < count:
            out = _step(model, token, current_cache, _cache_length(cache) + 1 + index, torch)
            current_cache, logits = out.past_key_values, out.logits[:, -1, :]
    return result, (clock() - start) * 1000.0


def _timed_prefill(model: Any, ids: Any, clock: Callable[[], float], torch: Any) -> tuple[Any, float]:
    start = clock()
    positions = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long)
    out = model(input_ids=ids, use_cache=True, position_ids=positions.unsqueeze(0), cache_position=positions)
    return out, (clock() - start) * 1000.0


def _timed_step(model: Any, token: Any, cache: object, position: int,
                clock: Callable[[], float], torch: Any) -> tuple[Any, float]:
    start = clock()
    out = _step(model, token, cache, _cache_length(cache), torch)
    return out, (clock() - start) * 1000.0


def _step(model: Any, token: Any, cache: object, position: int, torch: Any) -> Any:
    cache_position = torch.tensor([position], device=token.device, dtype=torch.long)
    return model(input_ids=token, past_key_values=cache, use_cache=True,
                 position_ids=cache_position.unsqueeze(0), cache_position=cache_position)


def _clone_cache(cache: object, *, like: object | None = None) -> object:
    source_pairs = to_legacy_cache(cache)
    if like is not None:
        like_pairs = to_legacy_cache(like)
        if len(source_pairs) != len(like_pairs):
            raise ValueError("cache layer counts differ")
        pairs = tuple(
            (k.detach().to(device=lk.device, dtype=lk.dtype).clone(),
             v.detach().to(device=lv.device, dtype=lv.dtype).clone())
            for (k, v), (lk, lv) in zip(source_pairs, like_pairs, strict=True)
        )
    else:
        pairs = tuple((k.detach().clone(), v.detach().clone()) for k, v in source_pairs)
    exemplar = cache if like is None else like
    return create_cache(pairs, dynamic=is_dynamic_cache(exemplar))


def _hybrid_cache(source: object, target: object, *, source_k: bool) -> object:
    source_layers, target_layers = _compatible_layers(source, target)
    pairs = tuple((sk.to(device=tk.device, dtype=tk.dtype) if source_k else tk,
                   tv if source_k else sv.to(device=tv.device, dtype=tv.dtype))
                  for (sk, sv), (tk, tv) in zip(source_layers, target_layers, strict=True))
    return _clone_cache(pairs, like=target)


def _interpolate_cache(target: object, source: object, alpha: float) -> object:
    source_layers, target_layers = _compatible_layers(source, target)
    pairs = tuple(((1.0 - alpha) * tk + alpha * sk.to(device=tk.device, dtype=tk.dtype),
                   (1.0 - alpha) * tv + alpha * sv.to(device=tv.device, dtype=tv.dtype))
                  for (sk, sv), (tk, tv) in zip(source_layers, target_layers, strict=True))
    return _clone_cache(pairs, like=target)


def _compatible_layers(source: object, target: object) -> tuple[Any, Any]:
    source_layers, target_layers = to_legacy_cache(source), to_legacy_cache(target)
    if len(source_layers) != len(target_layers) or any(
        sk.shape != tk.shape or sv.shape != tv.shape
        for (sk, sv), (tk, tv) in zip(source_layers, target_layers, strict=True)
    ):
        raise ValueError("source and target caches do not have identical geometry")
    return source_layers, target_layers


def _cache_metrics(target: object, source: object, torch: Any) -> list[dict[str, float | int]]:
    source_layers, target_layers = _compatible_layers(source, target)
    rows = []
    for index, ((sk, sv), (tk, tv)) in enumerate(zip(source_layers, target_layers, strict=True)):
        sk = sk.to(device=tk.device, dtype=tk.dtype)
        sv = sv.to(device=tv.device, dtype=tv.dtype)
        rows.append({"layer": index, "k_cosine": _cosine(tk, sk, torch),
                     "k_nrmse": _nrmse(tk, sk, torch), "v_cosine": _cosine(tv, sv, torch),
                     "v_nrmse": _nrmse(tv, sv, torch)})
    return rows


def _logit_metrics(reference: Any, candidate: Any, torch: Any) -> dict[str, Any]:
    p = torch.softmax(reference.float(), dim=-1)
    log_p = torch.log_softmax(reference.float(), dim=-1)
    log_q = torch.log_softmax(candidate.float(), dim=-1)
    ref_top = int(reference.argmax(-1).item())
    cand_top = int(candidate.argmax(-1).item())
    values = candidate.float().topk(min(2, candidate.shape[-1]), dim=-1).values
    margin = float(values[..., 0].item() - values[..., -1].item()) if values.shape[-1] > 1 else 0.0
    return {"logit_cosine": _cosine(reference, candidate, torch),
            "kl": float((p * (log_p - log_q)).sum(-1).mean().item()),
            "top1": ref_top == cand_top, "margin": margin}


def _cosine(a: Any, b: Any, torch: Any) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    denominator = torch.linalg.vector_norm(af) * torch.linalg.vector_norm(bf)
    if float(denominator.item()) == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).div(denominator).item())


def _nrmse(reference: Any, candidate: Any, torch: Any) -> float:
    rmse = torch.sqrt(torch.mean((reference.float() - candidate.float()) ** 2))
    scale = torch.sqrt(torch.mean(reference.float() ** 2))
    return float((rmse / scale).item()) if float(scale.item()) else float(rmse.item())


def _cache_length(cache: object) -> int:
    layers = to_legacy_cache(cache)
    return int(layers[0][0].shape[-2]) if layers else 0


def _encode(tokenizer: Any, prompt: str, torch: Any) -> Any:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    return torch.as_tensor(ids, dtype=torch.long)


def _device(model: Any, torch: Any) -> Any:
    try:
        return next(model.parameters()).device
    except (StopIteration, TypeError, AttributeError):
        return torch.device("cpu")


def _validate_same_geometry(source: LoadedCheckpoint, target: LoadedCheckpoint) -> None:
    if infer_model_shape(source.config) != infer_model_shape(target.config):
        raise ValueError("source and target models must have identical cache geometry")


def _common_prefix(left: Iterable[int], right: Iterable[int]) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def serializable_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Strip private tensor fields from a diagnostic result for JSON emission."""

    def clean(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {key: clean(item) for key, item in value.items() if not str(key).startswith("_")}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, tuple):
            return [clean(item) for item in value]
        return value
    return clean(result)
