"""Pinned vLLM Inkling2 worker-side persistent state export/restore primitive.

Source-checked against the pilot's official 0.35.0rc1.dev376+g899943466:
https://github.com/vllm-project/vllm/tree/899943466/vllm/models/inkling2/nvidia
``attention.py``: _pass_cache, _split_kv_cache; ``sconv.py``: stream semantics;
``inkling/nvidia/sconv_swa_attn.py``: InklingConvState; ``inkling2/configs.py``:
layer_visit_ids. Source fingerprints below came from that installed container.

Bind once inside EACH quiescent TP worker with ``from_model(worker_model)``.
The caller must supply this request's absolute logical block table for EVERY
attention/conv owner, after scheduler allocation and before block release.
``export_request`` copies only the next forward's live history to CPU;
``restore_request`` scatters it into already allocated destination pages.
Physical page sizes come from bound tensors, never from conv kernel size.

This primitive does not allocate blocks or change scheduler computed-token
metadata. The companion ``inkling_connector`` wires the pinned scheduler/worker
callbacks; ``inkling_gate`` launches a dedicated self-handoff check with every
rank's save/load receipts. GPU execution of that gate is still required before
claiming working released-model handoff. Source/layout tests here run on CPU.
Prefix caching, speculative decoding, PP/DCP/PCP are disabled by the gate.

The packed NVFP4/MXFP8 MoE stays resident in vLLM and is untouched. Hopper uses
its HummingExperts repacked weight path (moe.py/process_weights_after_loading),
which is not a verified drop-in HF quantized-experts interface. Conv state here
is BF16, whereas HF preserves FP32 inputs: do not claim cross-runtime numerical
equivalence. K/V and preconv K/V are TP-sharded; hidden conv streams are FULL
hidden-width replicas on each rank, not hidden/tp shards. This snapshot retains
W-1 local KV and K-1 convolution rows needed by the next forward, not arbitrary
training rows already evicted by the scheduler.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
from dataclasses import dataclass
from pathlib import Path

import torch

VERSION = "0.35.0rc1.dev376+g899943466"
FORMAT = "inkling-vllm-worker-state-v1"
SOURCE_HASHES = {
    "models/inkling2/nvidia/attention.py": "e9ef75a3cb380982d6ab15f921e38d506caa11f389b1fd184d6439216ab73e12",
    "models/inkling2/nvidia/sconv.py": "d5e6280d98887860b5ab160069cfb0ef23df9e77bf262e0428bfb5282a6081d9",
    "models/inkling/nvidia/sconv_swa_attn.py": "6b3c610e043ec00ce2a8ea65607eca9f15b1194d0951bda75c0494eac38db48a",
    "models/inkling2/configs.py": "ed9a063b12c6cb0aeb35a74e74ea8656c6ca9220d18fccec2369b15014abb231",
}


def verify_source(source_root, version):
    if version != VERSION:
        raise ValueError(f"requires pinned vLLM {VERSION}, got {version}")
    for relative, expected in SOURCE_HASHES.items():
        if hashlib.sha256((Path(source_root) / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"pinned vLLM source mismatch: {relative}")


@dataclass(frozen=True)
class VisitBuffers:
    logical_visit: int
    physical_layer: int
    pass_index: int
    attention_name: str
    convolution_name: str
    kv: torch.Tensor  # [physical_blocks, local_heads, physical_page, K|V]
    conv: torch.Tensor  # [physical_blocks, local_heads, physical_page, padded_streams]
    head_dim: int
    hidden_size: int
    window: int | None
    kernel_size: int
    stream_ranges: tuple[tuple[int, int], ...]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def from_model(model):
    """Bind the pinned ordinary or looped Inkling2 worker model."""
    distribution = importlib.metadata.distribution("vllm")
    verify_source(distribution.locate_file("vllm"), distribution.version)
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    _require((type(model).__module__, type(model).__name__) in {
        ("vllm.models.inkling2.nvidia.model", "Inkling2ForConditionalGeneration"),
        ("vllm.models.inkling2.nvidia.loop", "Inkling2LoopForConditionalGeneration"),
    },
             "expected pinned NVIDIA Inkling2 worker model")
    config = model.text_config
    _require(not config.loop_share_cache, "shared loop caches cannot represent independent logical visits")
    visits = []
    for physical, layer in enumerate(model.model.layers):
        ids = config.layer_visit_ids(physical)
        _require(len(ids) == len(layer.conv_states), "loop convolution visit count mismatch")
        for pass_index, logical in enumerate(ids):
            attention_name, kv = layer.attn._pass_cache(pass_index)
            conv = layer.conv_states[pass_index]
            visits.append(VisitBuffers(logical, physical, pass_index, attention_name, conv.prefix, kv, conv.kv_cache,
                                      layer.attn.head_dim, config.hidden_size,
                                      config.sliding_window_size if layer.is_local else None,
                                      config.sconv_kernel_size, conv.stream_ranges))
    return InklingWorkerState(visits, rank=get_tensor_model_parallel_rank(), world=get_tensor_model_parallel_world_size())


def from_registered_caches(vllm_config, kv_caches):
    """Bind connector-registered buffers using the actual static owner metadata."""
    distribution = importlib.metadata.distribution("vllm")
    verify_source(distribution.locate_file("vllm"), distribution.version)
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    config = vllm_config.model_config.hf_config.text_config
    _require(not config.loop_share_cache, "shared loop caches are unsupported")
    context = vllm_config.compilation_config.static_forward_context
    visits, used = [], set()
    for name, kv in kv_caches.items():
        match = re.fullmatch(r"(.+\.layers\.(\d+))\.attn(?:\.pass(\d+))?", name)
        if match is None:
            continue
        prefix, physical, repeat = match.group(1), int(match.group(2)), int(match.group(3) or 0)
        owner = context[name]
        _require(type(owner).__module__ == "vllm.models.inkling2.nvidia.attention", "unexpected attention owner")
        conv_name = prefix + ".conv_state" + (f".pass{repeat}" if repeat else "")
        conv_owner = context[conv_name]
        _require(type(conv_owner).__module__ == "vllm.models.inkling.nvidia.sconv_swa_attn",
                 "unexpected convolution owner")
        ids = config.layer_visit_ids(physical)
        _require(repeat < len(ids), "unexpected loop pass")
        visits.append(VisitBuffers(ids[repeat], physical, repeat, name, conv_name, kv, kv_caches[conv_name],
                                  owner.head_dim, config.hidden_size,
                                  config.sliding_window_size if physical in config.local_layer_ids else None,
                                  config.sconv_kernel_size, conv_owner.stream_ranges))
        used.update((name, conv_name))
    _require(used == set(kv_caches) and len(visits) == config.num_layer_visits,
             "registered caches include missing/unhandled owners (MTP/speculation is unsupported)")
    return InklingWorkerState(visits, rank=get_tensor_model_parallel_rank(), world=get_tensor_model_parallel_world_size())


def tables_from_groups(kv_cache_config, request_block_ids):
    """Expand pinned vLLM KVCacheGroup metadata; input tables index ABSOLUTE blocks.

    Use group.block_size / group.kv_cache_specs in this runtime. The repository's
    older connector's singular group.kv_cache_spec is absent in this build.
    """
    _require(len(kv_cache_config.kv_cache_groups) == len(request_block_ids), "missing request cache groups")
    tables = {}
    for group, ids in zip(kv_cache_config.kv_cache_groups, request_block_ids, strict=True):
        table = torch.as_tensor(ids, dtype=torch.long)
        for name in group.kv_cache_specs:
            _require(name not in tables, "duplicate cache owner group")
            tables[name] = table
    return tables


class InklingWorkerState:
    """Raw tensor primitive. Production binding uses from_model's pinned guard."""

    def __init__(self, visits, *, rank, world):
        self.visits = sorted(visits, key=lambda visit: visit.logical_visit)
        _require(type(rank) is int and type(world) is int and 0 <= rank < world, "invalid TP rank/world")
        self.rank, self.world = rank, world
        _require([v.logical_visit for v in self.visits] == list(range(len(self.visits))) and self.visits,
                 "missing or duplicate logical visits")
        names = [name for v in self.visits for name in (v.attention_name, v.convolution_name)]
        _require(len(names) == len(set(names)), "cache owners alias across logical visits")
        for v in self.visits:
            _require(v.kv.ndim == v.conv.ndim == 4 and v.kv.dtype == v.conv.dtype == torch.bfloat16,
                     "requires bound native BF16 paged KV and convolution tensors")
            heads = v.kv.shape[1]
            _require(heads > 0 and v.conv.shape[1] == heads and v.kv.shape[3] == 2 * v.head_dim,
                     "invalid local KV-head geometry")
            _require(v.hidden_size % heads == 0 and v.kernel_size >= 2
                     and (v.window is None or v.window >= 2), "invalid convolution/window geometry")
            hidden_per_head = v.hidden_size // heads
            expected = ((0, v.head_dim), (v.head_dim, v.head_dim), (2 * v.head_dim, hidden_per_head),
                        (2 * v.head_dim + hidden_per_head, hidden_per_head))
            _require(v.stream_ranges == expected and v.conv.shape[3] >= 2 * v.head_dim + 2 * hidden_per_head,
                     "expected K,V plus replicated full-width hidden convolution streams")

    def _signature(self):
        return [{"visit": v.logical_visit, "physical": v.physical_layer, "pass": v.pass_index,
                 "attention": v.attention_name, "convolution": v.convolution_name,
                 "heads": v.kv.shape[1], "head_dim": v.head_dim, "hidden_size": v.hidden_size,
                 "window": v.window, "kernel_size": v.kernel_size, "streams": list(v.stream_ranges)}
                for v in self.visits]

    @staticmethod
    def _slots(cache, table, start, stop):
        _require(isinstance(table, torch.Tensor) and table.ndim == 1 and table.dtype in (torch.int32, torch.int64),
                 "each owner needs one absolute request block table")
        positions = torch.arange(start, stop, dtype=torch.long, device=table.device)
        logical_blocks = positions // cache.shape[2]
        _require(len(positions) > 0 and int(logical_blocks[-1]) < len(table), "request block table is too short")
        blocks = table[logical_blocks].long()
        # Block zero is vLLM's shared null block, not request-owned storage.
        _require(bool(((blocks > 0) & (blocks < cache.shape[0])).all()), "required history is evicted/unallocated")
        slots = blocks * cache.shape[2] + positions % cache.shape[2]
        _require(slots.unique().numel() == slots.numel(), "request physical slots alias")
        return (blocks.to(cache.device), (positions % cache.shape[2]).to(cache.device))

    def request_slots(self):
        """Reuse validated physical indices across owners in the same KV cache group."""
        checked = {}

        def slots(cache, table, start, stop):
            key = (id(table), start, stop, cache.shape[0], cache.shape[2], cache.device)
            if key not in checked:
                checked[key] = self._slots(cache, table, start, stop)
            return checked[key]

        return slots

    def _ranges(self, visit, prefix_length):
        return (0 if visit.window is None else max(0, prefix_length - visit.window + 1),
                max(0, prefix_length - visit.kernel_size + 1))

    def _synchronize(self):
        for device in {tensor.device for v in self.visits for tensor in (v.kv, v.conv)}:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    @torch.no_grad()
    def export_request(self, block_tables, prefix_length, *, request_id):
        """Snapshot retained state after prefill, while scheduler holds all pages."""
        _require(type(prefix_length) is int and prefix_length > 0, "prefix_length must be positive")
        _require(isinstance(request_id, str) and request_id, "request identity is required")
        self._synchronize()
        states = []
        for v in self.visits:
            kv_start, conv_start = self._ranges(v, prefix_length)
            kb, ko = self._slots(v.kv, block_tables[v.attention_name], kv_start, prefix_length)
            cb, co = self._slots(v.conv, block_tables[v.convolution_name], conv_start, prefix_length)
            kv_rows = v.kv[kb, :, ko, :].cpu()
            conv_rows = v.conv[cb, :, co, :]
            groups = {"cached_k": kv_rows[..., :v.head_dim].clone(),
                      "cached_v": kv_rows[..., v.head_dim:].clone()}
            for name, (offset, width) in zip(("conv_k", "conv_v", "conv_attn", "conv_mlp"), v.stream_ranges, strict=True):
                groups[name] = conv_rows[..., offset:offset + width].flatten(1).cpu().clone()
            states.append({"kv_start": kv_start, "conv_start": conv_start, "groups": groups})
        return {"format": FORMAT, "runtime": VERSION, "rank": self.rank, "world": self.world,
                "request_id": request_id, "prefix_length": prefix_length, "signature": self._signature(), "states": states}

    @torch.no_grad()
    def restore_request(self, snapshot, block_tables):
        """Write allocated pages only; caller must update scheduler state separately.

        Validate ALL owners before the first write. Receiver pages must be
        exclusively owned, with no concurrent forwards or prefix-cache sharing.
        """
        _require(snapshot["format"] == FORMAT and snapshot["runtime"] == VERSION, "snapshot runtime mismatch")
        _require((snapshot["rank"], snapshot["world"]) == (self.rank, self.world), "snapshot TP ownership mismatch")
        _require(snapshot["signature"] == self._signature(), "snapshot native geometry/visit mismatch")
        length = snapshot["prefix_length"]
        _require(type(length) is int and length > 0 and len(snapshot["states"]) == len(self.visits), "invalid snapshot extent")
        plan = []
        slots = self.request_slots()
        finite = {}
        for v, state in zip(self.visits, snapshot["states"], strict=True):
            ks, cs = self._ranges(v, length)
            _require((state["kv_start"], state["conv_start"]) == (ks, cs), "snapshot position metadata mismatch")
            groups = state["groups"]
            expected = {"cached_k": (length - ks, v.kv.shape[1], v.head_dim),
                        "cached_v": (length - ks, v.kv.shape[1], v.head_dim)}
            expected.update({name: (length - cs, v.conv.shape[1] * width)
                             for name, (_, width) in zip(("conv_k", "conv_v", "conv_attn", "conv_mlp"), v.stream_ranges, strict=True)})
            _require(set(groups) == set(expected), "missing native state groups")
            for name, shape in expected.items():
                tensor = groups[name]
                _require(tensor.shape == shape and tensor.dtype == torch.bfloat16,
                         f"invalid {name} snapshot tensor")
                good = torch.isfinite(tensor).all()
                if tensor.device in finite:
                    finite[tensor.device].logical_and_(good)
                else:
                    finite[tensor.device] = good
            kv_slots = slots(v.kv, block_tables[v.attention_name], ks, length)
            conv_slots = slots(v.conv, block_tables[v.convolution_name], cs, length)
            plan.append((v, groups, kv_slots, conv_slots))
        if not all(bool(ok) for ok in finite.values()):
            for _, groups, _, _ in plan:
                for name, value in groups.items():
                    _require(bool(torch.isfinite(value).all()), f"invalid {name} snapshot tensor")
            raise ValueError("nonfinite snapshot tensor")
        self._synchronize()
        for v, groups, (kb, ko), (cb, co) in plan:
            v.kv[kb, :, ko, :] = torch.cat((groups["cached_k"], groups["cached_v"]), -1).to(v.kv.device)
            for name, (offset, width) in zip(("conv_k", "conv_v", "conv_attn", "conv_mlp"), v.stream_ranges, strict=True):
                v.conv[cb, :, co, offset:offset + width] = groups[name].reshape(-1, v.conv.shape[1], width).to(v.conv.device)
        self._synchronize()
