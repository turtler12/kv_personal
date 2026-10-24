"""kvt-backed runner factory for the Qwen2.5 full benchmark.

Set ``Q25_FULL_RESOURCES=module:function``. The function receives ``arms``,
``sweep_path`` and ``provenance`` and returns a mapping with loaded resources:
``models``, ``tokenizers``, and for transfer ``mapper``, ``source_rope``,
``target_rope``. This file delegates all cache execution to kvt.
"""
from __future__ import annotations

import importlib
import os
from typing import Any, Mapping, Sequence

from kvt import arm as arm_mod
from kvt.benchmarks.spec import BenchmarkRow
from kvt.evaluate_benchmark import (
    _PrefixCache,
    _decode_tail,
    _encode as _benchmark_encode,
    _native_result,
    _prefill,
    _score,
    _transfer_split_result,
    split_ctx_window,
)
from kvt.decode import _torch
from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
from research.router.research.real_kv_transfer.functional_benchmark_runner import (
    _eos_token_ids,
    extract_final_response,
)


def _resource_factory() -> Any:
    spec = os.environ.get("Q25_FULL_RESOURCES", "")
    module_name, sep, attr = spec.partition(":")
    if not sep:
        raise RuntimeError("set Q25_FULL_RESOURCES=module:function")
    return getattr(importlib.import_module(module_name), attr)


def _row(case: Mapping[str, Any]) -> BenchmarkRow:
    source = case.get("source", {})
    choices = source.get("choices") or [""]
    label = source.get("label", 0)
    if not isinstance(choices, list) or not all(isinstance(item, str) for item in choices):
        raise ValueError(f"{case['id']}: choices must be a list of strings")
    if not isinstance(label, int) or isinstance(label, bool) or not 0 <= label < len(choices):
        raise ValueError(f"{case['id']}: label must index choices")
    split = bool(source.get(
        "split", source.get("context") is not None and source.get("tail") is not None or bool(case.get("prefix"))
    ))
    prompt = str(case["prefix"]) + str(case["probe"])
    return BenchmarkRow(
        exact_id=str(case["id"]), prompt=prompt, choices=choices, label=label,
        context=str(case["prefix"]) if split else None,
        tail=str(case["probe"]) if split else None,
    )


def _short_transfer(resources: Mapping[str, Any], arm: Any, row: BenchmarkRow) -> Mapping[str, Any]:
    """Run the frozen all-but-last-token handoff used by short MC benchmarks."""
    torch = _torch()
    tokenizer = resources["tokenizers"][arm.model]
    tokens = torch.tensor([_benchmark_encode(tokenizer, row.prompt)], dtype=torch.long)
    result = arm_mod.run_bridged(
        resources["models"][arm.source_model], resources["models"][arm.model],
        resources["mapper"], tokens, bridge="mapped",
        source_rope=resources["source_rope"], target_rope=resources["target_rope"],
    )
    return _score(resources["models"][arm.model], tokenizer, row, result.logits, result.cache)


def _qwen_message(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def _generative_parts(case: Mapping[str, Any]) -> tuple[str, str]:
    """Render byte-stable Qwen2.5 chat prefix/probe spans for free-form cases."""
    source = case.get("source", {})
    dataset = str(source.get("dataset", source.get("task", case.get("task", "")))).lower()
    provenance = source.get("provenance", {})
    if dataset == "mrcr" and provenance.get("context_messages") is not None:
        prefix = "".join(
            _qwen_message(str(message["role"]), str(message["content"]))
            for message in provenance["context_messages"]
        )
        query = provenance["query_message"]
        probe = _qwen_message(str(query["role"]), str(query["content"])) + "<|im_start|>assistant\n"
        return prefix, probe
    if dataset in {"mrcr", "locomo"}:
        context = str(source.get("context", case.get("prefix", ""))).strip()
        query = str(source.get("query", case.get("probe", ""))).strip()
        if dataset == "locomo":
            query += "\nAnswer using only the information in the conversation. Keep the answer concise."
        return f"<|im_start|>user\n{context}\n\n", f"{query}<|im_end|>\n<|im_start|>assistant\n"
    return str(case["prefix"]), str(case["probe"])


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _greedy_generate_sharded(
    model: Any, logits: Any, legacy_cache: Any, *, tokenizer: Any, max_new_tokens: int,
) -> list[int]:
    """Greedy decode while keeping each KV layer beside its sharded decoder layer."""
    torch = _torch()
    legacy = to_legacy_cache(legacy_cache)
    layers = model.model.layers
    moved = tuple(
        (
            key.to(device=next(layers[index].parameters()).device),
            value.to(device=next(layers[index].parameters()).device),
        )
        for index, (key, value) in enumerate(legacy)
    )
    dynamic = create_dynamic_cache(moved)
    position = int(moved[0][0].shape[2])
    device = logits.device
    eos_ids = _eos_token_ids(tokenizer, model)
    next_logits = logits
    generated: list[int] = []
    for offset in range(max_new_tokens):
        token = torch.argmax(next_logits, dim=-1, keepdim=True)
        token_id = int(token.item())
        generated.append(token_id)
        if token_id in eos_ids:
            break
        cache_position = torch.tensor([position + offset], device=device, dtype=torch.long)
        with torch.inference_mode():
            output = model(
                input_ids=token,
                past_key_values=dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        dynamic = output.past_key_values
        next_logits = output.logits[:, -1, :]
    return generated


def _generate(model: Any, tokenizer: Any, logits: Any, cache: Any, max_new_tokens: int) -> Mapping[str, Any]:
    token_ids = _greedy_generate_sharded(
        model, logits, cache, tokenizer=tokenizer, max_new_tokens=max_new_tokens,
    )
    return {
        "response": extract_final_response(tokenizer, token_ids),
        "continuation_token_ids": token_ids,
        "generation_truncated": len(token_ids) == max_new_tokens,
    }


def _freeform_native(
    model: Any, tokenizer: Any, case: Mapping[str, Any], prefixes: _PrefixCache, max_new_tokens: int,
) -> Mapping[str, Any]:
    prefix_text, probe_text = _generative_parts(case)
    prefix_ids, probe_ids = _encode(tokenizer, prefix_text), _encode(tokenizer, probe_text)
    cache = prefixes.get(prefix_text, "native", lambda: _prefill(model, prefix_ids))
    logits, full_cache = _decode_tail(model, probe_ids, cache)
    output = dict(_generate(model, tokenizer, logits, full_cache, max_new_tokens))
    output.update(prefix_tokens=len(prefix_ids), probe_tokens=len(probe_ids))
    return output


def _freeform_transfer(
    resources: Mapping[str, Any], arm: Any, case: Mapping[str, Any], prefixes: _PrefixCache,
    max_new_tokens: int,
) -> Mapping[str, Any]:
    source_model = resources["models"][arm.source_model]
    target_model = resources["models"][arm.model]
    tokenizer = resources["tokenizers"][arm.model]
    source_tokenizer = resources["tokenizers"][arm.source_model]
    prefix_text, probe_text = _generative_parts(case)
    source_prefix = _encode(source_tokenizer, prefix_text)
    prefix_ids, probe_ids = _encode(tokenizer, prefix_text), _encode(tokenizer, probe_text)
    if source_prefix != prefix_ids:
        raise ValueError(f"{case['id']}: source and target tokenization differ")
    window, source_ids, target_ids = split_ctx_window(
        prefix_ids, probe_ids, window=arm.native_window, sink=arm.native_sink,
    )
    source_cache = prefixes.get(
        prefix_text, f"source:-{window}" if window else "source", lambda: _prefill(source_model, source_ids),
    )

    def anchored() -> Any:
        bridged = arm_mod.bridge_cache(
            source_model, target_model, resources["mapper"], source_cache, bridge="mapped",
            source_rope=resources["source_rope"], target_rope=resources["target_rope"],
        )
        if not arm.native_sink:
            return bridged
        native = prefixes.get(
            prefix_text, f"sink:{arm.native_sink}", lambda: _prefill(target_model, prefix_ids[:arm.native_sink]),
        )
        return arm_mod.splice_native_sink(native, bridged, arm.native_sink)

    bridged = prefixes.get(
        prefix_text, f"mapped:s{arm.native_sink}:w{window}", anchored,
    )
    logits, full_cache = _decode_tail(target_model, target_ids, bridged)
    output = dict(_generate(target_model, tokenizer, logits, full_cache, max_new_tokens))
    output.update(prefix_tokens=len(prefix_ids), probe_tokens=len(probe_ids))
    return output


def build_runners(*, arms: Sequence[Any], sweep_path: Any, provenance: Mapping[str, Any]):
    resources = _resource_factory()(arms=arms, sweep_path=sweep_path, provenance=provenance)
    models = resources["models"]
    tokenizers = resources["tokenizers"]
    max_new_tokens = int(resources.get("max_new_tokens", 512))

    def native(model_name: str):
        prefixes = _PrefixCache(None)

        def run(case: Mapping[str, Any]) -> Mapping[str, Any]:
            source = case.get("source", {})
            if source.get("choices"):
                return _native_result(models[model_name], tokenizers[model_name], _row(case), prefixes, model_name)
            return _freeform_native(
                models[model_name], tokenizers[model_name], case, prefixes, max_new_tokens,
            )

        return run

    runners = {}
    for arm in arms:
        if arm.kind == "native":
            runners[arm.name] = native(arm.model)
            continue
        prefixes = _PrefixCache(None)

        def transfer(case: Mapping[str, Any], arm=arm, prefixes=prefixes) -> Mapping[str, Any]:
            source = case.get("source", {})
            if not source.get("choices"):
                return _freeform_transfer(resources, arm, case, prefixes, max_new_tokens)
            row = _row(case)
            if row.context is None:
                return _short_transfer(resources, arm, row)
            return _transfer_split_result(
                models[arm.source_model], models[arm.model], tokenizers[arm.model],
                resources["mapper"], row, prefixes, split=arm.transfer_split,
                bridge="mapped", srope=resources["source_rope"], trope=resources["target_rope"],
                sink=arm.native_sink, window=arm.native_window,
            )

        runners[arm.name] = transfer
    return runners
