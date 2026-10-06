#!/usr/bin/env python3
"""Development-only native-prefix repair diagnostic for mapped Qwen caches.

For each mapped cache this experiment runs exactly the first N target decoder
layers over the full prefix, then replaces only those N mapped K/V layers with
the resulting native target K/V.  This is an explicit hybrid with measured
target-prefix work.  It is never reported as zero-target-prefill transfer.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Iterable, Sequence

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import diagnose_mapper as diagnostic  # noqa: E402
from dataset_v3 import load_training_splits  # noqa: E402
from engine import _canonical_context_ids, _decode_suffix_ids, _dynamic_cache  # noqa: E402
from learned_mapper import LoadedMapper  # noqa: E402


class _StopForward(RuntimeError):
    """Private control-flow exception raised after the requested decoder layer."""


def _model_devices(model: Any) -> tuple[torch.device, ...]:
    devices = {parameter.device for parameter in model.parameters()}
    return tuple(sorted(devices, key=str))


def _sync(devices: Iterable[torch.device]) -> None:
    for device in set(devices):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()


@torch.inference_mode()
def native_prefix_layers(
    target: Any,
    input_ids: torch.Tensor,
    layer_count: int,
) -> tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], dict[str, Any]]:
    """Execute exactly the first ``layer_count`` target layers for a prefix.

    A caller-owned DynamicCache survives the scoped stop exception. Hooks are
    always removed, including when model execution itself fails.
    """

    total_layers = int(target.config.num_hidden_layers)
    if isinstance(layer_count, bool) or not 0 <= layer_count <= total_layers:
        raise ValueError(f"layer_count must be in [0, {total_layers}]")
    prefix_tokens = int(input_ids.shape[-1])
    if layer_count == 0:
        return (), {
            "executed_layers": [],
            "target_forward_lengths": [],
            "layer_token_work": 0,
            "prefix_tokens": prefix_tokens,
        }

    from transformers import DynamicCache

    cache = DynamicCache(config=target.config)
    executed: list[int] = []
    handles = []

    def trace(index: int):
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if hidden is None:
                raise RuntimeError("decoder trace could not identify hidden states")
            executed.append(index)
            if int(hidden.shape[-2]) != prefix_tokens:
                raise RuntimeError("partial prefix layer received an unexpected token length")

        return hook

    def stop(_module: Any, _args: tuple[Any, ...], _output: Any) -> None:
        raise _StopForward

    try:
        for index, layer in enumerate(target.model.layers):
            handles.append(layer.register_forward_pre_hook(trace(index), with_kwargs=True))
        if layer_count < total_layers:
            handles.append(target.model.layers[layer_count - 1].register_forward_hook(stop))
        try:
            if layer_count == total_layers:
                output = target(
                    input_ids=input_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
            else:
                target.model(
                    input_ids=input_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
        except _StopForward:
            pass
    finally:
        for handle in handles:
            handle.remove()

    expected = list(range(layer_count))
    if executed != expected:
        raise RuntimeError(f"partial receiver executed layers {executed}, expected {expected}")
    raw_pairs = tuple(
        (cache.layers[index].keys, cache.layers[index].values)
        for index in range(layer_count)
    )
    if any(key is None or value is None for key, value in raw_pairs):
        raise RuntimeError("partial receiver did not populate every requested cache layer")
    pairs = tuple((key.detach(), value.detach()) for key, value in raw_pairs)
    return pairs, {
        "executed_layers": executed,
        "target_forward_lengths": [prefix_tokens] * layer_count,
        "layer_token_work": prefix_tokens * layer_count,
        "prefix_tokens": prefix_tokens,
    }


def splice_native_prefix(
    mapped_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    native_prefix: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if len(native_prefix) > len(mapped_pairs):
        raise ValueError("native prefix has more layers than the mapped cache")
    return tuple(native_prefix) + tuple(mapped_pairs[len(native_prefix) :])


def _eos_ids(target: Any, tokenizer: Any) -> set[int]:
    value = getattr(tokenizer, "eos_token_id", None)
    if value is None:
        value = target.config.eos_token_id
    if value is None:
        return set()
    return {int(value)} if isinstance(value, int) else {int(item) for item in value}


@torch.inference_mode()
def _decode(
    target: Any,
    tokenizer: Any,
    cache_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    query: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    suffix, query_tokens = _decode_suffix_ids(
        tokenizer, query, thinking=False, close_thinking=True
    )
    input_device = target.get_input_embeddings().weight.device
    devices = _model_devices(target)
    lengths: list[int] = []

    def record(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None:
            lengths.append(int(ids.shape[-1]))

    handle = target.register_forward_pre_hook(record, with_kwargs=True)
    _sync(devices)
    started = time.perf_counter()
    generated: list[int] = []
    ended = False
    try:
        cache = _dynamic_cache(
            tuple((key.clone(), value.clone()) for key, value in cache_pairs)
        )
        result = target(
            input_ids=torch.tensor([suffix], dtype=torch.long, device=input_device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        token = int(result.logits[0, -1].argmax(-1).item())
        _sync(devices)
        first_token_ms = (time.perf_counter() - started) * 1000.0
        eos = _eos_ids(target, tokenizer)
        while len(generated) < max_new_tokens:
            if token in eos:
                ended = True
                break
            generated.append(token)
            if len(generated) >= max_new_tokens:
                break
            result = target(
                input_ids=torch.tensor([[token]], dtype=torch.long, device=input_device),
                past_key_values=result.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            token = int(result.logits[0, -1].argmax(-1).item())
    finally:
        handle.remove()
    _sync(devices)
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True).strip(),
        "eos": ended,
        "generated_tokens": len(generated),
        "query_tokens": query_tokens,
        "first_token_ms": first_token_ms,
        "full_decode_ms": (time.perf_counter() - started) * 1000.0,
        "target_forward_lengths": lengths,
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    return {
        arm: {
            "questions": len(items),
            "correct": sum(int(item["correct"]) for item in items),
            "accuracy": sum(int(item["correct"]) for item in items) / max(1, len(items)),
            "eos_rate": sum(int(item["decode"]["eos"]) for item in items) / max(1, len(items)),
            "median_setup_ms": statistics.median(item["setup_ms"] for item in items),
            "median_first_token_ms": statistics.median(
                item["setup_ms"] + item["decode"]["first_token_ms"] for item in items
            ),
        }
        for arm, items in grouped.items()
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_tokenizer, target_tokenizer, source, target = diagnostic._load(args)
    documents = load_training_splits(args.dataset)["dev"][: args.dev_documents]
    mapper = LoadedMapper(
        args.checkpoint,
        source,
        target,
        args.source_device,
        source_identity=(diagnostic.trainer.SOURCE_ID, args.source_revision),
        target_identity=(diagnostic.trainer.TARGET_ID, args.target_revision),
        layer_chunk_size=8,
    )
    repair_layers = tuple(args.repair_layers)
    target_layers = int(target.config.num_hidden_layers)
    if any(layer < 0 or layer >= target_layers for layer in repair_layers):
        raise ValueError(f"repair layers must be in [0, {target_layers - 1}]")
    devices = (*_model_devices(source), *_model_devices(target), mapper.device)
    rows: list[dict[str, Any]] = []
    document_rows: list[dict[str, Any]] = []

    for document in documents:
        source_ids = torch.tensor(
            [_canonical_context_ids(source_tokenizer, document["context"])],
            dtype=torch.long,
            device=source.get_input_embeddings().weight.device,
        )
        target_ids_list = _canonical_context_ids(target_tokenizer, document["context"])
        if source_ids[0].cpu().tolist() != target_ids_list:
            raise ValueError("source and target canonical context tokenizations differ")
        target_ids = torch.tensor(
            [target_ids_list], dtype=torch.long,
            device=target.get_input_embeddings().weight.device,
        )

        _sync(devices)
        started = time.perf_counter()
        source_output = source(
            input_ids=source_ids, use_cache=True, logits_to_keep=1
        )
        _sync(devices)
        source_prefix_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        mapped_pairs = mapper.map(source_output.past_key_values)
        _sync(devices)
        map_ms = (time.perf_counter() - started) * 1000.0

        arms: dict[str, tuple[tuple[tuple[torch.Tensor, torch.Tensor], ...], float, dict[str, Any]]] = {}
        for layer_count in repair_layers:
            _sync(devices)
            started = time.perf_counter()
            native_prefix, trace = native_prefix_layers(target, target_ids, layer_count)
            _sync(devices)
            partial_ms = (time.perf_counter() - started) * 1000.0
            arms[f"hybrid_native_prefix_{layer_count}"] = (
                splice_native_prefix(mapped_pairs, native_prefix),
                source_prefix_ms + map_ms + partial_ms,
                {**trace, "partial_receiver_prefill_ms": partial_ms},
            )

        _sync(devices)
        started = time.perf_counter()
        native_pairs, native_trace = native_prefix_layers(
            target, target_ids, target_layers
        )
        _sync(devices)
        native_ms = (time.perf_counter() - started) * 1000.0
        arms[f"native_{target_layers}"] = (
            native_pairs,
            native_ms,
            {
                **native_trace,
                "partial_receiver_prefill_ms": native_ms,
            },
        )

        document_rows.append(
            {
                "document_id": document["id"],
                "context_tokens": len(target_ids_list),
                "source_prefix_ms": source_prefix_ms,
                "map_ms": map_ms,
                "arms": {arm: trace for arm, (_cache, _setup, trace) in arms.items()},
            }
        )
        for question_index, question in enumerate(document["questions"]):
            for arm, (cache_pairs, setup_ms, trace) in arms.items():
                decoded = _decode(
                    target,
                    target_tokenizer,
                    cache_pairs,
                    question["query"],
                    args.max_new_tokens,
                )
                rows.append(
                    {
                        "document_id": document["id"],
                        "question_index": question_index,
                        "category": question["category"],
                        "arm": arm,
                        "gold": question["answer"],
                        "correct": decoded["eos"] and decoded["text"] == str(question["answer"]),
                        "setup_ms": setup_ms,
                        "source_prefix_ms": source_prefix_ms if arm.startswith("hybrid") else 0.0,
                        "map_ms": map_ms if arm.startswith("hybrid") else 0.0,
                        "partial_receiver_prefill_ms": trace["partial_receiver_prefill_ms"],
                        "prefix_trace": trace,
                        "decode": decoded,
                    }
                )
        print(json.dumps({"event": "hybrid_document", **document_rows[-1]}), flush=True)

    return {
        "schema": "onetriangle.hybrid-native-prefix-diagnostic.v1",
        "development_only": True,
        "test_accessed": False,
        "claim_boundary": "Every N>0 hybrid performs measured target prefix work in exactly N decoder layers.",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset": str(Path(args.dataset).resolve()),
        "dev_documents": len(documents),
        "repair_layers": list(repair_layers),
        "native_control_layers": target_layers,
        "summary": _summary(rows),
        "documents": document_rows,
        "rows": rows,
    }


def _repair_layers(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("repair layers must be comma-separated integers") from None
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("repair layers must be non-empty and unique")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-revision", default=diagnostic.trainer.SOURCE_REVISION)
    parser.add_argument("--target-revision", default=diagnostic.trainer.TARGET_REVISION)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-devices", default="cuda:1,cuda:2")
    parser.add_argument("--dev-documents", type=int, default=8)
    parser.add_argument("--repair-layers", type=_repair_layers, default=(0, 1, 4, 8, 16))
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261003)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 1 <= args.dev_documents <= 8:
        raise ValueError("dev-documents must be in [1, 8]")
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive")
    result = run(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps({"event": "complete", "output": str(output), "summary": result["summary"]}), flush=True)


if __name__ == "__main__":
    main()
