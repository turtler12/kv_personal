"""Apply fitted six-state ridge maps to a real recorded HF Mini cache.

``apply_ridge`` accepts native caches/configs and embeddings, never a receiver
model. Small has read only its native opening; this function appends translated
context state without running Small on that context. Return values are a native
Small DynamicCache, complete attention mask, and an auditable receipt.

Scope: optional native opening, batch-one unpadded text, full Mini recording,
single-device HF. For raw N-token latency inputs, record Mini on the first N-1
tokens, pass small_head_snapshot=None and empty head_input_ids, then run Small
only on the final native token. Zero-head cache dtype defaults to float32; pass
cache_dtype for the deployed receiver precision. No receiver forward constructs
that cache. No vLLM/TP8 integration or transfer-quality guarantee. Mini's
full recording must already fit host memory. Map weights load one at a time;
only retained target rows are mapped in bounded row batches. The output global
KV cache still grows with prefix length. Models/weights are never copied here.

For repeated serving, construct ResidentRidge(path, provenance, device="cuda:0")
before requests and pass it in place of checkpoint_dir. All FP32 maps are hashed,
validated, copied into resident memory once, and multiplied on that device.
load_wall_seconds includes synchronized initialization; each receipt reports
synchronized application wall time separately. Caller end-to-end timing must
also include Mini capture, transport and Small continuation. close() releases
owned weights (the CUDA allocator may retain reserved memory); the context
manager closes automatically. The path-based reference mode includes disk IO,
validation and map transfers in every application and defaults to CPU.

Offline CLI consumes torch.save bundles with keys mini_snapshot, mini_config
(dict), small_head_snapshot, small_config (dict), input_ids, head_input_ids,
mini_embeddings ([1,T,E], actual normalized Mini input embeddings), provenance.
It saves the translated Small snapshot and receipt. Both snapshots/configs must
come from the source-bound runtime supported by inkling_state_bridge.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from scripts.inkling_ridge_fit import STATES, file_digest, require
from scripts.inkling_state_bridge import (
    STATE_NAMES,
    _backend,
    _validate,
    export_state,
    logical_visits,
    restore_state,
)


def nearest_source_visits(mini_config, small_config, target_visit):
    """Two compatible execution visits nearest normalized depth, stable ties."""
    mini_config, small_config = mini_config.get_text_config(), small_config.get_text_config()
    source, target = logical_visits(mini_config), logical_visits(small_config)
    require(type(target_visit) is int and 0 <= target_visit < len(target), "invalid target visit")
    kind = small_config.layer_types[target[target_visit][0]]
    candidates = [i for i, (physical, _) in enumerate(source) if mini_config.layer_types[physical] == kind]
    require(len(candidates) >= 2, "need two source visits with the same attention type")
    depth = target_visit / max(len(target) - 1, 1)
    return sorted(candidates, key=lambda i: (abs(i / max(len(source) - 1, 1) - depth), i))[:2]


def _rows(cache, visits, visit, state, start, stop):
    layer = cache.layers[visits[visit][1]]
    if state in ("cached_k", "cached_v"):
        tensor = layer.keys if state == "cached_k" else layer.values
        return tensor[:, :, start:stop, :].transpose(1, 2).flatten(2)
    return layer.conv_states[STATE_NAMES.index(state) - 2][..., start:stop].transpose(1, 2)


def _check_index(directory, provenance):
    index = json.loads((directory / "index.json").read_text())
    run = index["run"]
    require(index["complete"] is True, "ridge checkpoint is incomplete")
    require(run["format"] == "inkling-ridge-checkpoint-v1", "unsupported ridge format")
    require(run["provenance"] == provenance, "checkpoint model/tokenizer/capture provenance mismatch")
    require(run["input_order"] == ["mini_visit_0", "mini_visit_1", "mini_embedding_t", "mini_embedding_t_minus_1"]
            and run["intercept"] is False and run["center"] is False, "unsupported ridge input convention")
    return index


def _load_map(directory, index, map_id, ref):
    path = (directory / ref["path"]).resolve()
    require(path.is_relative_to(directory.resolve()), "map path escapes checkpoint directory")
    require(file_digest(path) == ref["sha256"], "checkpoint digest mismatch")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    metadata, weights = checkpoint["metadata"], checkpoint["W"]
    require(all(metadata.get(key) == value for key, value in index["run"].items()), "map provenance mismatch")
    spec = metadata["map"]
    require(spec["id"] == map_id and spec["state"] in STATES
            and metadata["quantity"] == STATES[spec["state"]], "map identity/quantity mismatch")
    require(weights.dtype == torch.float32 and weights.ndim == 2 and bool(torch.isfinite(weights).all()),
            "invalid map shape/dtype/values")
    return checkpoint


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class ResidentRidge:
    """Verified checkpoint residency for repeated single-device applications."""

    def __init__(self, directory, provenance, *, device="cpu", dtype=torch.float32, map_device=None):
        started = time.perf_counter()
        require(dtype in (torch.float32, torch.bfloat16), "unsupported resident map precision")
        self.device = torch.device(device)
        require(self.device.type in {"cpu", "cuda"}, "mapper device must be cpu or cuda")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        _sync(self.device)
        directory = Path(directory)
        self.index = _check_index(directory, provenance)
        self._entries = []
        self.closed = False
        self.resident_bytes = 0
        for map_id, ref in self.index["maps"].items():
            checkpoint = _load_map(directory, self.index, map_id, ref)
            # copy=True also detaches CPU residency from mmap-backed files.
            destination = map_device(checkpoint["metadata"]["map"]) if map_device is not None else self.device
            weights = checkpoint["W"].detach().to(destination, dtype=dtype, copy=True)
            self._entries.append((map_id, copy.deepcopy(ref), checkpoint["metadata"], weights))
            self.resident_bytes += weights.numel() * weights.element_size()
        _sync(self.device)
        self.load_wall_seconds = time.perf_counter() - started

    def close(self):
        _sync(self.device)
        self._entries.clear()
        self.resident_bytes = 0
        self.closed = True

    def __enter__(self):
        require(not self.closed, "resident mapper is closed")
        return self

    def __exit__(self, *_):
        self.close()


def _empty_receiver(config, *, device, dtype):
    """Initialize native buffer geometry without executing any receiver token."""
    config, cache_cls, _ = _backend(config)
    cache = cache_cls(config=config)
    for physical, slot in logical_visits(config):
        local = config.layer_types[physical] == "hybrid_sliding"
        heads = config.swa_num_key_value_heads if local else config.num_key_value_heads
        width = config.swa_head_dim if local else config.head_dim
        layer = cache.layers[slot]
        for idx in range(4):
            channels = heads * width if idx < 2 else config.hidden_size
            kernel = config.sconv_kernel_size if idx < 2 else config.conv_kernel_size
            layer.lazy_initialization(conv_states=torch.empty((1, channels, 0), device=device, dtype=dtype),
                                      state_idx=idx, conv_kernel_size=kernel)
        empty = torch.empty((1, heads, 0, width), device=device, dtype=dtype)
        layer.update(empty, empty.clone())
    return cache


@torch.no_grad()
def apply_ridge(checkpoint_dir, mini_cache, mini_config, small_head_snapshot, small_config,
                *, mini_embeddings, input_ids, head_input_ids, provenance, batch_rows=512, device=None,
                cache_dtype=torch.float32):
    """Translate a contiguous context after an exact shared native opening.

    ``input_ids`` includes Mini opening+context; ``head_input_ids`` is the actual
    Small opening. Token IDs and provenance are caller-supplied identity records.
    Mini must have recorded from token zero, and embeddings must be from its
    input embedding module (including its embedding normalization).
    """
    started = time.perf_counter()
    resident = checkpoint_dir if isinstance(checkpoint_dir, ResidentRidge) else None
    if resident is not None:
        require(not resident.closed, "resident mapper is closed")
    device = torch.device(device if device is not None else resident.device if resident is not None else "cpu")
    require(device.type in {"cpu", "cuda"}, "mapper device must be cpu or cuda")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    require(resident is None or device == resident.device, "resident weights and application device must match")
    _sync(device)
    require(type(batch_rows) is int and batch_rows > 0, "batch_rows must be positive")
    mini_config, cache_cls, _ = _backend(mini_config)
    small_config = small_config.get_text_config()
    require(small_config.model_type == "inkling2_text", "receiver must be non-looping Inkling2 Small")
    length = _validate(mini_cache, mini_config, cache_cls)
    require(all(layer.record_past for layer in mini_cache.layers), "Mini needs full-prefix recording")
    require(input_ids.dtype == head_input_ids.dtype == torch.int64 and input_ids.shape == (1, length)
            and head_input_ids.ndim == 2 and head_input_ids.shape[0] == 1,
            "token IDs must be aligned batch-one int64 tensors")
    head_length = head_input_ids.shape[1]
    require(0 <= head_length < length, "native opening must be shorter than the translated prefix")
    if head_length:
        require(small_head_snapshot is not None and small_head_snapshot["prefix_length"] == head_length,
                "receiver snapshot must contain only the nonempty native opening")
        require(bool((small_head_snapshot["attention_mask"] == 1).all()), "padded prefixes are unsupported")
    else:
        require(small_head_snapshot is None, "zero-head transfer requires no receiver snapshot")
    require(torch.equal(input_ids[:, :head_length].cpu(), head_input_ids.cpu()), "native opening token IDs differ")
    require(mini_embeddings.is_floating_point() and mini_embeddings.shape == (1, length, mini_config.hidden_size)
            and bool(torch.isfinite(mini_embeddings).all()), "invalid Mini input embeddings")
    require(mini_cache.layers[0].keys.shape[0] == 1, "only batch-one caches are supported")
    source_visits, target_visits = logical_visits(mini_config), logical_visits(small_config)
    directory = None if resident is not None else Path(checkpoint_dir)
    index = resident.index if resident is not None else _check_index(directory, provenance)
    require(index["run"]["provenance"] == provenance, "checkpoint model/tokenizer/capture provenance mismatch")
    require(len(index["maps"]) == len(target_visits) * 6, "need all six maps for every receiver visit")
    require(cache_dtype in {torch.float16, torch.bfloat16, torch.float32}, "unsupported receiver cache dtype")
    target = (restore_state(small_head_snapshot, small_config, device=device) if head_length else
              _empty_receiver(small_config, device=device, dtype=cache_dtype))
    require(target.layers[0].keys.shape[0] == 1, "receiver opening must have batch size one")
    require(not any(layer.record_past for layer in target.layers), "receiver opening must use native eviction")
    seen, used = set(), []
    def entries():
        if resident is not None:
            yield from resident._entries
        else:
            for map_id, ref in index["maps"].items():
                checkpoint = _load_map(directory, index, map_id, ref)
                yield map_id, ref, checkpoint["metadata"], checkpoint["W"].to(device)

    for map_id, ref, metadata, weights in entries():
        spec = metadata["map"]
        visit, state, sources = spec["target_visit"], spec["state"], spec["source_visits"]
        require(spec["id"] == map_id and state in STATES and metadata["quantity"] == STATES[state],
                "map identity/quantity mismatch")
        require(type(visit) is int and 0 <= visit < len(target_visits) and (visit, state) not in seen,
                "duplicate or invalid target map")
        require(sources == nearest_source_visits(mini_config, small_config, visit),
                "source visits must be the nearest compatible logical visits")
        seen.add((visit, state))
        physical, slot = target_visits[visit]
        layer = target.layers[slot]
        is_kv = state in ("cached_k", "cached_v")
        conv_idx = STATE_NAMES.index(state) - 2
        capacity = (length if small_config.layer_types[physical] == "hybrid" else small_config.sliding_window - 1
                    ) if is_kv else layer.conv_kernel_size[conv_idx]
        start = max(head_length, length - capacity)
        native = (layer.keys if state == "cached_k" else layer.values) if is_kv else layer.conv_states[conv_idx]
        output_width = native.shape[1] * native.shape[3] if is_kv else native.shape[1]
        source_width = _rows(mini_cache, source_visits, sources[0], state, start, start + 1).shape[-1]
        require(tuple(weights.shape) == (2 * (source_width + mini_config.hidden_size), output_width),
                "invalid map shape/dtype/values")
        mapped = torch.empty((1, length - start, output_width), dtype=native.dtype, device=native.device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for offset in range(start, length, batch_rows):
            stop = min(length, offset + batch_rows)
            rows = [_rows(mini_cache, source_visits, src, state, offset, stop).to(device, torch.float32)
                    for src in sources]
            current = mini_embeddings[:, offset:stop].to(device, torch.float32)
            previous = mini_embeddings[:, max(0, offset - 1):stop - 1].to(device, torch.float32)
            if offset == 0:
                previous = torch.cat((torch.zeros_like(current[:, :1]), previous), dim=1)
            features = torch.cat((*rows, current, previous), dim=-1)
            finite.logical_and_(torch.isfinite(features).all())
            prediction = features @ weights
            finite.logical_and_(torch.isfinite(prediction).all())
            mapped[:, offset - start:stop - start].copy_(prediction)
        require(bool(finite), "non-finite Mini features or mapped states")
        if is_kv:
            mapped = mapped.reshape(1, -1, native.shape[1], native.shape[3]).transpose(1, 2)
            joined = torch.cat((native, mapped), dim=2)[:, :, -capacity:, :].contiguous()
            setattr(layer, "keys" if state == "cached_k" else "values", joined)
        else:
            layer.conv_states[conv_idx] = torch.cat((native, mapped.transpose(1, 2)), dim=-1)[..., -capacity:].contiguous()
            layer.has_previous_state[conv_idx] = True
        used.append({"id": map_id, "sha256": ref["sha256"], "source_visits": sources,
                     "target_visit": visit, "state": state, "mapped_positions": [start, length]})
        del weights, mapped
    require(seen == {(visit, state) for visit in range(len(target_visits)) for state in STATE_NAMES},
            "missing receiver state maps")
    for layer in target.layers:
        layer.cumulative_length_linear.fill_(length)
        if layer.is_sliding:
            layer.cumulative_length = length
    _validate(target, small_config, cache_cls)
    mask = torch.ones((1, length), dtype=torch.long, device=device)
    receipt = {"format": "inkling-ridge-application-v1", "manifest_sha256": index["run"]["manifest_sha256"],
               "provenance": provenance, "native_head_tokens": head_length, "translated_context_tokens": length - head_length,
               "receiver_context_forward_tokens": 0, "prefix_length": length, "maps": used,
               "scope": "HF single-device forward-only",
               "mapper_mode": "resident" if resident is not None else "reference",
               "mapper_device": str(device), "mapper_weights_loaded_per_request": resident is None,
               "resident_load_wall_seconds": resident.load_wall_seconds if resident is not None else None}
    _sync(device)
    receipt["application_wall_seconds"] = time.perf_counter() - started
    return target, mask, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-rows", type=int, default=512)
    parser.add_argument("--device", default="cpu", help="reference application device; includes per-map IO/transfers")
    parser.add_argument("--cache-dtype", choices=["float32", "bfloat16", "float16"], default="float32",
                        help="receiver cache dtype for a zero-head bundle")
    args = parser.parse_args()
    from transformers import AutoConfig

    bundle = torch.load(args.bundle, weights_only=True, map_location="cpu", mmap=True)
    configs = []
    for key in ("mini_config", "small_config"):
        data = dict(bundle[key])
        configs.append(AutoConfig.for_model(data.pop("model_type"), **data))
    mini_config, small_config = configs
    mini = restore_state(bundle["mini_snapshot"], mini_config)
    cache, mask, receipt = apply_ridge(args.checkpoint, mini, mini_config, bundle["small_head_snapshot"], small_config,
                                     mini_embeddings=bundle["mini_embeddings"], input_ids=bundle["input_ids"],
                                     head_input_ids=bundle["head_input_ids"], provenance=bundle["provenance"],
                                     batch_rows=args.batch_rows, device=args.device,
                                     cache_dtype=getattr(torch, args.cache_dtype))
    torch.save({"snapshot": export_state(cache, small_config, attention_mask=mask), "receipt": receipt}, args.output)
    print(json.dumps({"prefix_length": receipt["prefix_length"], "maps": len(receipt["maps"])}))


if __name__ == "__main__":
    main()
