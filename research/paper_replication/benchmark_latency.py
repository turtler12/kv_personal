"""Reproduce HeteroFold Table 4 latency boundaries on two H100 GPUs.

This is an engineering harness, not a simulator.  Its default protocol fails
closed unless it can run BF16 FlashAttention-2 on two peer-accessible H100s
connected by NVLink.  Source prefill is performed before the primary timing;
the separately reported fresh-source diagnostic includes it.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from typing import Any, Iterator, Mapping, Sequence

import torch
from torch import Tensor, nn


sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterofold import (  # noqa: E402
    ChatFraming,
    encode_with_offsets,
    rotate_half,
    shared_boundary_alignment,
)
from benchmark_qa import _model_identity  # noqa: E402
from prepare_native_controls import build_controls, load_public_rows  # noqa: E402


PAPER_LENGTHS = (4096, 16384, 32768)
CONTROL_MAX_MEAN_KL = 0.01
CONTROL_MAX_LOGIT_DELTA = 0.5
MIN_H100_80GB_BYTES = 75 * 1024**3


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                         encoding="utf-8")
    os.replace(temporary, path)


def synchronize(devices: Sequence[torch.device]) -> None:
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


@contextmanager
def timed_stage(result: dict[str, float], name: str,
                devices: Sequence[torch.device]) -> Iterator[None]:
    synchronize(devices)
    start = time.perf_counter()
    yield
    synchronize(devices)
    result[name] = (time.perf_counter() - start) * 1000.0


def median_total_run(runs: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Select the actual median-total run, preserving its observed stages."""
    if not runs or len(runs) % 2 == 0:
        raise ValueError("median selection requires a nonempty odd number of runs")
    return sorted(runs, key=lambda item: float(item["total_ms"]))[len(runs) // 2]


def parse_nvlink(topology: str, physical_a: int, physical_b: int) -> str | None:
    """Return the nvidia-smi topology cell for two physical GPU indices."""
    ansi_escape = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
    rows = [ansi_escape.sub("", line).split()
            for line in topology.splitlines() if ansi_escape.sub("", line).strip()]
    header = next((row for row in rows if row and row[0] == "GPU0" and "X" not in row), None)
    target = next((row for row in rows if row and row[0] == f"GPU{physical_a}"
                   and "X" in row), None)
    if header is None or target is None or f"GPU{physical_b}" not in header:
        return None
    # Data rows have a leading row label that the whitespace-split header lacks.
    column = header.index(f"GPU{physical_b}") + 1
    return target[column] if column < len(target) else None


def visible_physical_devices() -> tuple[int, ...] | None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return tuple(range(torch.cuda.device_count()))
    fields = [field.strip() for field in visible.split(",") if field.strip()]
    if not fields or not all(field.isdigit() for field in fields):
        return None
    return tuple(int(field) for field in fields)


def nvidia_topology() -> str:
    try:
        return subprocess.run(["nvidia-smi", "topo", "-m"], check=True, text=True,
                              capture_output=True, timeout=15).stdout
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        raise RuntimeError("nvidia-smi topology inspection failed") from exc


def validate_runtime(source_device: torch.device, target_device: torch.device, backend: str,
                     *, allow_protocol_deviation: bool = False) -> dict[str, Any]:
    """Validate paper hardware/kernel invariants before loading large models."""
    deviations = []
    if source_device.type != "cuda" or target_device.type != "cuda":
        deviations.append("devices_are_not_cuda")
    if source_device == target_device:
        deviations.append("models_do_not_use_separate_gpus")
    if backend != "flash_attention_2":
        deviations.append("attention_backend_is_not_flash_attention_2")
    if torch.cuda.device_count() < 2:
        deviations.append("fewer_than_two_visible_cuda_devices")

    names, capacities = [], []
    if source_device.type == target_device.type == "cuda" and torch.cuda.device_count() >= 2:
        names = [torch.cuda.get_device_name(source_device), torch.cuda.get_device_name(target_device)]
        capacities = [torch.cuda.get_device_properties(device).total_memory
                      for device in (source_device, target_device)]
        if any("H100" not in name for name in names):
            deviations.append("devices_are_not_both_H100")
        if any(capacity < MIN_H100_80GB_BYTES for capacity in capacities):
            deviations.append("devices_are_not_H100_80GB_capacity")
        peer = bool(torch.cuda.can_device_access_peer(source_device.index or 0,
                                                      target_device.index or 0))
        if not peer:
            deviations.append("cuda_peer_access_unavailable")
    else:
        peer = False

    topology = nvidia_topology() if torch.cuda.is_available() else ""
    physical = visible_physical_devices()
    link = None
    if physical is not None and source_device.index is not None and target_device.index is not None:
        if max(source_device.index, target_device.index) < len(physical):
            link = parse_nvlink(topology, physical[source_device.index], physical[target_device.index])
    if link is None or not link.startswith("NV"):
        deviations.append("selected_gpu_pair_not_verified_as_NVLink")
    if deviations and not allow_protocol_deviation:
        raise RuntimeError("paper latency protocol unavailable: " + ", ".join(deviations))
    return {"device_names": names, "device_total_memory_bytes": capacities,
            "peer_access": peer, "topology": topology,
            "selected_link": link, "protocol_deviations": deviations}


def measurement_order(repetitions: int) -> list[tuple[str, str]]:
    """Rotate the two primary methods across successive repetitions."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    return [("transfer", "native") if index % 2 == 0 else ("native", "transfer")
            for index in range(repetitions)]


def validate_loaded_backend(model: nn.Module, backend: str,
                            *, allow_protocol_deviation: bool = False) -> str | None:
    configs = [getattr(model, "config", None)]
    nested = getattr(getattr(model, "model", None), "language_model", None)
    configs.append(getattr(nested, "config", None))
    observed = next((getattr(config, "_attn_implementation", None) for config in configs
                     if getattr(config, "_attn_implementation", None)), None)
    if observed != backend and not allow_protocol_deviation:
        raise RuntimeError(f"loaded model backend {observed!r}, expected {backend!r}")
    return observed


def build_latency_fixture(public_rows: Sequence[Mapping[str, Any]], tokenizer: Any,
                          framing: ChatFraming, lengths: Sequence[int], question: str,
                          *, batch_size: int = 2) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct two public-provenance rows with exact article tokens per length."""
    if batch_size != 2:
        raise ValueError("Table 4 protocol fixes batch size at two")
    if len(public_rows) < batch_size:
        raise ValueError("at least two public rows are required for a batch fixture")
    output: list[dict[str, Any]] = []
    for batch_index in range(batch_size):
        rotated = list(public_rows[batch_index:]) + list(public_rows[:batch_index])
        targets = [int(length) + len(framing.front) for length in lengths]
        controls, _metadata = build_controls(rotated, tokenizer, framing, targets, question)
        for length, row in zip(lengths, controls, strict=True):
            row = dict(row)
            row["id"] = f"table4-control-{length}-batch{batch_index}"
            construction = dict(row["construction"])
            construction.update({"target_receiver_article_tokens": int(length),
                                 "table4_batch_index": batch_index,
                                 "article_excludes_chat_and_question": True,
                                 "engineering_fixture": True})
            row["construction"] = construction
            output.append(row)
    metadata = {
        "format": "heterofold-table4-latency-fixture-v1",
        "engineering_fixture": True,
        "paper_article_token_boundary": "article before question/options/chat formatting",
        "batch_size": batch_size,
        "lengths": [int(length) for length in lengths],
        "receiver_chat_front": list(framing.front),
        "receiver_chat_back": list(framing.back),
        "text_construction": (
            "ordered concatenation and repetition of public calibration contexts; "
            "not original published QuALITY article IDs"),
    }
    return output, metadata


@dataclass(frozen=True)
class Geometry:
    source_layers: int
    receiver_layers: int
    source_width: int
    receiver_width: int


class FoldedBatchMapper:
    """Inference-only folded maps resident on the receiver GPU."""

    def __init__(self, checkpoint: Mapping[str, Any], device: torch.device,
                 dtype: torch.dtype = torch.bfloat16):
        if checkpoint.get("format") != "heterofold-folded-v1":
            raise ValueError("unsupported folded checkpoint format")
        raw_geometry = checkpoint["geometry"]
        self.geometry = Geometry(**{key: int(raw_geometry[key]) for key in asdict(
            Geometry(0, 0, 0, 0))})
        self.neighbors = [[int(index) for index in group] for group in checkpoint["neighbors"]]
        if len(self.neighbors) != self.geometry.receiver_layers:
            raise ValueError("folded neighbor geometry does not match receiver layers")
        self.device, self.dtype = device, dtype
        checkpoint_tensors = [entry[name] for kind in ("k", "v")
                              for entry in checkpoint["maps"][kind]
                              for name in ("rms", "affine", "bias")]
        self.checkpoint_dtypes = sorted({str(tensor.dtype) for tensor in checkpoint_tensors})
        self.checkpoint_parameter_bytes = sum(
            tensor.numel() * tensor.element_size() for tensor in checkpoint_tensors)
        self.maps: dict[str, list[dict[str, Tensor]]] = {"k": [], "v": []}
        for kind in ("k", "v"):
            entries = checkpoint["maps"][kind]
            if len(entries) != self.geometry.receiver_layers:
                raise ValueError(f"folded {kind} layer count mismatch")
            for entry in entries:
                self.maps[kind].append({name: entry[name].to(device=device, dtype=dtype)
                                        for name in ("rms", "affine", "bias")})
        self.runtime_parameter_bytes = sum(
            tensor.numel() * tensor.element_size()
            for entries in self.maps.values() for entry in entries for tensor in entry.values())

    def storage_metadata(self) -> dict[str, Any]:
        runtime_dtype = str(self.dtype)
        return {"checkpoint_dtypes": self.checkpoint_dtypes,
                "checkpoint_parameter_bytes": self.checkpoint_parameter_bytes,
                "runtime_map_dtype": runtime_dtype,
                "runtime_parameter_bytes": self.runtime_parameter_bytes,
                "checkpoint_cast_at_load": any(value != runtime_dtype
                                               for value in self.checkpoint_dtypes),
                "paper_runtime_requires_bfloat16": True}

    def map_layer(self, raw: Mapping[str, Sequence[Tensor]], alignment: Tensor,
                  layer: int, kind: str) -> Tensor:
        """Map a padded source batch to receiver raw K/V, [B,T,width]."""
        if alignment.ndim != 2 or kind not in self.maps:
            raise ValueError("alignment must be [batch,tokens] and kind must be k or v")
        features = []
        for sender_layer in self.neighbors[layer]:
            tensor = raw[kind][sender_layer]
            index = alignment.to(tensor.device)[:, :, None].expand(-1, -1, tensor.shape[-1])
            features.append(tensor.gather(1, index))
        x = torch.cat(features, dim=-1).to(self.device, self.dtype)
        entry = self.maps[kind][layer]
        return (x / entry["rms"]) @ entry["affine"] + entry["bias"]


class GPUDecoder:
    """GPU-resident projection capture and batched native-cache construction."""

    def __init__(self, outer: nn.Module):
        self.outer = outer.eval().requires_grad_(False)
        model = outer.model
        self.decoder = model.language_model if hasattr(model, "language_model") else model
        self.head = outer.lm_head
        self.layers = self.decoder.layers
        self.config = self.decoder.config
        self.device = next(self.decoder.parameters()).device
        self.dtype = next(self.decoder.parameters()).dtype
        self.kv_heads = int(self.config.num_key_value_heads)
        query_heads = int(self.config.num_attention_heads)
        self.head_dim = int(getattr(self.config, "head_dim", 0)
                            or self.config.hidden_size // query_heads)
        self.kv_width = self.kv_heads * self.head_dim

    @torch.no_grad()
    def capture_gpu(self, input_ids: Tensor, attention_mask: Tensor) -> dict[str, list[Tensor]]:
        """Capture pre-normalization K/V without CPU staging."""
        values: dict[str, list[Tensor | None]] = {
            "k": [None] * len(self.layers), "v": [None] * len(self.layers)}
        handles = []
        for index, layer in enumerate(self.layers):
            for kind in ("k", "v"):
                projection = getattr(layer.self_attn, f"{kind}_proj")

                def save(_module: nn.Module, _args: tuple[Any, ...], output: Any,
                         i: int = index, c: str = kind) -> None:
                    tensor = output[0] if isinstance(output, tuple) else output
                    values[c][i] = tensor.detach()

                handles.append(projection.register_forward_hook(save))
        try:
            self.decoder(input_ids=input_ids.to(self.device),
                         attention_mask=attention_mask.to(self.device), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if any(item is None for kind in values.values() for item in kind):
            raise RuntimeError("projection capture missed a layer")
        return {kind: [item for item in tensors if item is not None]
                for kind, tensors in values.items()}

    def _rope(self, length: int, positions: Tensor, batch: int) -> tuple[Tensor, Tensor]:
        dummy = torch.zeros(batch, length, 1, device=self.device, dtype=self.dtype)
        cos, sin = self.decoder.rotary_emb(dummy, positions)
        return cos.to(self.dtype), sin.to(self.dtype)

    @torch.no_grad()
    def append_mapped_layer(self, cache: Any, raw_k: Tensor, raw_v: Tensor,
                            layer: int, start_position: int) -> Any:
        batch, length, _width = raw_k.shape
        positions = torch.arange(start_position, start_position + length,
                                 device=self.device)[None].expand(batch, -1)
        cos, sin = self._rope(length, positions, batch)
        keys = raw_k.to(self.device, self.dtype).reshape(
            batch, length, self.kv_heads, self.head_dim)
        norm = getattr(self.layers[layer].self_attn, "k_norm", None)
        if norm is not None:
            keys = norm(keys)
        keys = keys.transpose(1, 2)
        keys = keys * cos[:, None] + rotate_half(keys) * sin[:, None]
        values = raw_v.to(self.device, self.dtype).reshape(
            batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        cache.update(keys, values, layer)
        return cache

    @torch.no_grad()
    def prefix_cache(self, ids: Tensor) -> Any:
        from transformers import DynamicCache
        cache = DynamicCache(config=self.config)
        if ids.shape[1]:
            self.decoder(input_ids=ids.to(self.device), past_key_values=cache, use_cache=True)
        return cache

    @torch.no_grad()
    def first_logits(self, ids: Tensor, cache: Any | None = None) -> Tensor:
        return self.suffix_logits(ids, 1, cache)

    @torch.no_grad()
    def suffix_logits(self, ids: Tensor, suffix_length: int,
                      cache: Any | None = None) -> Tensor:
        if suffix_length < 1 or suffix_length > ids.shape[1]:
            raise ValueError("invalid suffix length")
        outputs = self.decoder(input_ids=ids.to(self.device), past_key_values=cache,
                               use_cache=cache is not None)
        return self.head(outputs.last_hidden_state[:, -suffix_length:, :])


def _pad_batch(rows: Sequence[Sequence[int]], device: torch.device) -> tuple[Tensor, Tensor]:
    maximum = max(len(row) for row in rows)
    ids = torch.zeros(len(rows), maximum, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for index, row in enumerate(rows):
        ids[index, :len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        mask[index, :len(row)] = 1
    return ids, mask


def tokenize_protocol_rows(rows: Sequence[Mapping[str, Any]], source_tokenizer: Any,
                           receiver_tokenizer: Any, framing: ChatFraming
                           ) -> dict[str, Any]:
    source_ids, receiver_ids, alignments, suffixes = [], [], [], []
    for row in rows:
        sender, sender_offsets = encode_with_offsets(source_tokenizer, str(row["text"]))
        receiver, receiver_offsets = encode_with_offsets(receiver_tokenizer, str(row["text"]))
        alignment = shared_boundary_alignment(sender_offsets, receiver_offsets)
        suffix, _ = encode_with_offsets(receiver_tokenizer, "\n\n" + str(row["question"]))
        source_ids.append(sender)
        receiver_ids.append(receiver)
        alignments.append(alignment)
        suffixes.append(suffix + list(framing.back))
    if len({len(ids) for ids in receiver_ids}) != 1:
        raise ValueError("receiver article lengths differ inside batch")
    if len({tuple(ids) for ids in suffixes}) != 1:
        raise ValueError("Table 4 batch requires a common question/options suffix")
    return {"source_ids": source_ids, "receiver_ids": receiver_ids,
            "alignment": alignments, "suffix_ids": suffixes,
            "front_ids": [list(framing.front)] * len(rows)}


def _transfer_raw(raw: Mapping[str, Sequence[Tensor]], target: torch.device
                  ) -> dict[str, list[Tensor]]:
    return {kind: [tensor.to(target, non_blocking=True) for tensor in tensors]
            for kind, tensors in raw.items()}


def _raw_bytes(raw: Mapping[str, Sequence[Tensor]]) -> int:
    return sum(tensor.numel() * tensor.element_size()
               for tensors in raw.values() for tensor in tensors)


def source_cache_signature(raw: Mapping[str, Sequence[Tensor]]) -> dict[str, Any]:
    content = {}
    for kind, tensors in raw.items():
        content[kind] = []
        for tensor in tensors:
            # Byte views support BF16, unlike NumPy's numeric BF16 conversion.
            payload = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            content[kind].append(_sha256_bytes(payload))
    return {"data_ptrs": {kind: [tensor.data_ptr() for tensor in tensors]
                          for kind, tensors in raw.items()},
            "shapes": {kind: [list(tensor.shape) for tensor in tensors]
                       for kind, tensors in raw.items()},
            "dtypes": {kind: [str(tensor.dtype) for tensor in tensors]
                       for kind, tensors in raw.items()},
            "content_sha256": content,
            "bytes": _raw_bytes(raw)}


def run_with_cuda_peak(function: Any, devices: Sequence[torch.device],
                       receiver_device: torch.device) -> dict[str, Any]:
    """Measure absolute and additional receiver allocation from an in-run baseline."""
    for device in devices:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    baseline: dict[str, int] = {}

    def mark_receiver_baseline() -> None:
        if receiver_device.type != "cuda":
            baseline["allocated_bytes"] = 0
            baseline["reserved_bytes"] = 0
            return
        synchronize((receiver_device,))
        baseline["allocated_bytes"] = torch.cuda.memory_allocated(receiver_device)
        baseline["reserved_bytes"] = torch.cuda.memory_reserved(receiver_device)
        torch.cuda.reset_peak_memory_stats(receiver_device)

    result = function(mark_receiver_baseline)
    if "allocated_bytes" not in baseline:
        raise RuntimeError("measured run did not mark the receiver baseline")
    result["cuda_peak_memory"] = {
        str(device): {"allocated_bytes": torch.cuda.max_memory_allocated(device),
                      "reserved_bytes": torch.cuda.max_memory_reserved(device)}
        for device in devices if device.type == "cuda"}
    if receiver_device.type == "cuda":
        absolute = result["cuda_peak_memory"][str(receiver_device)]
        result["receiver_memory"] = {
            "baseline_allocated_bytes": baseline["allocated_bytes"],
            "baseline_reserved_bytes": baseline["reserved_bytes"],
            "absolute_peak_allocated_bytes": absolute["allocated_bytes"],
            "absolute_peak_reserved_bytes": absolute["reserved_bytes"],
            "additional_peak_allocated_bytes": max(
                0, absolute["allocated_bytes"] - baseline["allocated_bytes"]),
            "additional_peak_reserved_bytes": max(
                0, absolute["reserved_bytes"] - baseline["reserved_bytes"]),
            "baseline_boundary": "immediately before handoff/work",
        }
    else:
        result["receiver_memory"] = {
            "baseline_allocated_bytes": 0, "baseline_reserved_bytes": 0,
            "absolute_peak_allocated_bytes": 0, "absolute_peak_reserved_bytes": 0,
            "additional_peak_allocated_bytes": 0, "additional_peak_reserved_bytes": 0,
            "baseline_boundary": "CPU test double",
        }
    return result


def parameter_bytes(module: nn.Module) -> int:
    return sum(tensor.numel() * tensor.element_size()
               for tensor in list(module.parameters()) + list(module.buffers()))


def target_live_memory_estimate(source_raw: Mapping[str, Sequence[Tensor]], target: GPUDecoder,
                                mapper: FoldedBatchMapper, batch: int, article_tokens: int,
                                chat_front_tokens: int) -> dict[str, int]:
    element_size = torch.empty((), dtype=target.dtype).element_size()
    cache_tokens = article_tokens + chat_front_tokens
    cache = (batch * cache_tokens * len(target.layers) * 2 * target.kv_width * element_size)
    mapped_transient = batch * article_tokens * target.kv_width * 2 * element_size
    components = {"receiver_model_parameters_and_buffers": parameter_bytes(target.outer),
                  "transferred_source_raw_kv": _raw_bytes(source_raw),
                  "receiver_native_kv_cache": cache,
                  "folded_mapper_parameters": mapper.runtime_parameter_bytes,
                  "one_layer_mapped_kv_transient": mapped_transient}
    components["total_excluding_attention_workspace_and_allocator"] = sum(components.values())
    return components


def native_control_metrics(native: Tensor, reconstructed: Tensor,
                           *, reconstructed_prefix_cache_length: int,
                           native_prefix_cache_length: int, expected_prefix: int,
                           reconstructed_final_cache_length: int,
                           native_final_cache_length: int, expected_final: int) -> dict[str, Any]:
    if native.shape != reconstructed.shape or native.ndim != 3:
        raise ValueError("native control logits must have matching [batch,suffix,vocab] shape")
    native = native.float()
    reconstructed = reconstructed.float()
    native_log_probs = torch.log_softmax(native, dim=-1)
    reconstructed_log_probs = torch.log_softmax(reconstructed, dim=-1)
    kl = (native_log_probs.exp() * (native_log_probs - reconstructed_log_probs)).sum(-1)
    max_delta = float((native - reconstructed).abs().max().item())
    argmax_equal = bool(torch.equal(native.argmax(-1), reconstructed.argmax(-1)))
    evidence = {
        "suffix_wide_exact_argmax": argmax_equal,
        "mean_full_vocab_kl": float(kl.mean().item()),
        "max_logit_delta": max_delta,
        "reconstructed_prefix_cache_length": reconstructed_prefix_cache_length,
        "native_prefix_cache_length": native_prefix_cache_length,
        "expected_prefix_cache_length": expected_prefix,
        "reconstructed_final_cache_length": reconstructed_final_cache_length,
        "native_final_cache_length": native_final_cache_length,
        "expected_final_cache_length": expected_final,
    }
    evidence["passed"] = bool(
        argmax_equal
        and evidence["mean_full_vocab_kl"] <= CONTROL_MAX_MEAN_KL
        and max_delta <= CONTROL_MAX_LOGIT_DELTA
        and reconstructed_prefix_cache_length == expected_prefix
        and native_prefix_cache_length == expected_prefix
        and reconstructed_final_cache_length == expected_final
        and native_final_cache_length == expected_final
    )
    evidence["gates"] = {
        "mean_full_vocab_kl_max": CONTROL_MAX_MEAN_KL,
        "max_logit_delta_max": CONTROL_MAX_LOGIT_DELTA,
        "suffix_wide_exact_argmax": True,
        "exact_cache_lengths": True,
    }
    return evidence


class Table4Benchmark:
    def __init__(self, source: GPUDecoder, target: GPUDecoder, mapper: FoldedBatchMapper,
                 source_tokenizer: Any, receiver_tokenizer: Any, framing: ChatFraming):
        self.source, self.target, self.mapper = source, target, mapper
        self.source_tokenizer, self.receiver_tokenizer = source_tokenizer, receiver_tokenizer
        self.framing = framing
        self.devices = (source.device, target.device)
        expected = (len(source.layers), len(target.layers), source.kv_width, target.kv_width)
        observed = (mapper.geometry.source_layers, mapper.geometry.receiver_layers,
                    mapper.geometry.source_width, mapper.geometry.receiver_width)
        if observed != expected:
            raise ValueError(f"folded/model geometry mismatch: checkpoint={observed}, models={expected}")
        if any(index < 0 or index >= len(source.layers)
               for group in mapper.neighbors for index in group):
            raise ValueError("folded checkpoint references an unavailable source layer")

    def prepare_source(self, rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, list[Tensor]], dict[str, Any]]:
        tokenized = tokenize_protocol_rows(rows, self.source_tokenizer,
                                           self.receiver_tokenizer, self.framing)
        ids, mask = _pad_batch(tokenized["source_ids"], self.source.device)
        return self.source.capture_gpu(ids, mask), tokenized

    def capture_source_only(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Tensor]]:
        source_ids = [encode_with_offsets(self.source_tokenizer, str(row["text"]))[0]
                      for row in rows]
        ids, mask = _pad_batch(source_ids, self.source.device)
        return self.source.capture_gpu(ids, mask)

    def transfer_once(self, rows: Sequence[Mapping[str, Any]], source_raw: Mapping[str, Sequence[Tensor]],
                      mark_receiver_baseline: Any | None = None) -> dict[str, Any]:
        stages: dict[str, float] = {}
        with timed_stage(stages, "tokenization_alignment_ms", self.devices):
            tokens = tokenize_protocol_rows(rows, self.source_tokenizer,
                                            self.receiver_tokenizer, self.framing)
            alignment = torch.as_tensor(tokens["alignment"], dtype=torch.long,
                                        device=self.target.device)
            front = torch.as_tensor(tokens["front_ids"], dtype=torch.long,
                                    device=self.target.device)
            suffix = torch.as_tensor(tokens["suffix_ids"], dtype=torch.long,
                                     device=self.target.device)
        if mark_receiver_baseline is not None:
            mark_receiver_baseline()
        with timed_stage(stages, "source_to_target_payload_ms", self.devices):
            transferred = _transfer_raw(source_raw, self.target.device)
        with timed_stage(stages, "mapping_cache_construction_ms", self.devices):
            # Chat-front target work is deliberately inside the timed boundary.
            cache = self.target.prefix_cache(front)
            for layer in range(self.mapper.geometry.receiver_layers):
                mapped_k = self.mapper.map_layer(transferred, alignment, layer, "k")
                mapped_v = self.mapper.map_layer(transferred, alignment, layer, "v")
                self.target.append_mapped_layer(
                    cache, mapped_k, mapped_v, layer, len(self.framing.front))
                del mapped_k, mapped_v
        with timed_stage(stages, "receiver_question_to_first_logit_ms", self.devices):
            logits = self.target.first_logits(suffix, cache)
            _ = logits[:, -1, :].float().sum().item()
        total = sum(stages.values())
        argmax = logits[:, -1, :].argmax(-1).tolist()
        del cache, transferred, logits
        return {"total_ms": total, "stages": stages, "payload_bytes": _raw_bytes(source_raw),
                "first_token_argmax": argmax}

    def native_once(self, rows: Sequence[Mapping[str, Any]],
                    mark_receiver_baseline: Any | None = None) -> dict[str, Any]:
        stages: dict[str, float] = {}
        if mark_receiver_baseline is not None:
            mark_receiver_baseline()
        with timed_stage(stages, "tokenization_template_ms", self.devices):
            tokens = tokenize_protocol_rows(rows, self.source_tokenizer,
                                            self.receiver_tokenizer, self.framing)
            full = [list(self.framing.front) + article + suffix
                    for article, suffix in zip(tokens["receiver_ids"], tokens["suffix_ids"], strict=True)]
            if len({len(ids) for ids in full}) != 1:
                raise ValueError("native batch lengths differ")
            ids = torch.as_tensor(full, dtype=torch.long, device=self.target.device)
        with timed_stage(stages, "native_prefill_to_first_logit_ms", self.devices):
            logits = self.target.first_logits(ids)
            _ = logits[:, -1, :].float().sum().item()
        argmax = logits[:, -1, :].argmax(-1).tolist()
        del logits
        return {"total_ms": sum(stages.values()), "stages": stages,
                "first_token_argmax": argmax}

    def fresh_source_once(self, rows: Sequence[Mapping[str, Any]],
                          mark_receiver_baseline: Any | None = None) -> dict[str, Any]:
        stages: dict[str, float] = {}
        if mark_receiver_baseline is not None:
            mark_receiver_baseline()
        with timed_stage(stages, "fresh_source_tokenization_prefill_ms", self.devices):
            raw = self.capture_source_only(rows)
        transfer = self.transfer_once(rows, raw)
        stages.update(transfer["stages"])
        return {"total_ms": sum(stages.values()), "stages": stages,
                "payload_bytes": transfer["payload_bytes"],
                "first_token_argmax": transfer["first_token_argmax"]}

    @torch.no_grad()
    def native_raw_reconstruction_control(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Rebuild the receiver's own BF16 raw cache and compare every suffix logit."""
        from transformers import DynamicCache

        tokens = tokenize_protocol_rows(rows, self.source_tokenizer,
                                        self.receiver_tokenizer, self.framing)
        prefixes = [front + article for front, article in zip(
            tokens["front_ids"], tokens["receiver_ids"], strict=True)]
        prefix_ids, prefix_mask = _pad_batch(prefixes, self.target.device)
        receiver_raw = self.target.capture_gpu(prefix_ids, prefix_mask)
        if any(tensor.dtype != torch.bfloat16
               for tensors in receiver_raw.values() for tensor in tensors):
            raise RuntimeError("native raw-cache control capture is not BF16")
        capture_dtype = str(receiver_raw["k"][0].dtype)
        cache = DynamicCache(config=self.target.config)
        for layer in range(len(self.target.layers)):
            self.target.append_mapped_layer(
                cache, receiver_raw["k"][layer], receiver_raw["v"][layer], layer, 0)
        reconstructed_prefix_cache_length = int(cache.get_seq_length())
        suffix = torch.as_tensor(tokens["suffix_ids"], dtype=torch.long,
                                 device=self.target.device)
        reconstructed = self.target.suffix_logits(suffix, suffix.shape[1], cache).float()
        reconstructed_final_cache_length = int(cache.get_seq_length())
        # Bound the 32K batch-2 control: release raw projections and the rebuilt
        # cache before materializing the native split cache.
        del receiver_raw, cache
        native_cache = self.target.prefix_cache(prefix_ids)
        native_prefix_cache_length = int(native_cache.get_seq_length())
        native = self.target.suffix_logits(suffix, suffix.shape[1], native_cache).float()
        native_final_cache_length = int(native_cache.get_seq_length())
        del native_cache
        expected_prefix = prefix_ids.shape[1]
        expected_final = expected_prefix + suffix.shape[1]
        evidence = native_control_metrics(
            native, reconstructed,
            reconstructed_prefix_cache_length=reconstructed_prefix_cache_length,
            native_prefix_cache_length=native_prefix_cache_length,
            expected_prefix=expected_prefix,
            reconstructed_final_cache_length=reconstructed_final_cache_length,
            native_final_cache_length=native_final_cache_length,
            expected_final=expected_final)
        evidence.update({
            "batch_size": len(rows),
            "receiver_article_tokens": len(tokens["receiver_ids"][0]),
            "suffix_tokens": suffix.shape[1],
            "dtype": capture_dtype,
            "backend": getattr(self.target.config, "_attn_implementation", None),
            "reference": "native split prefix_cache followed by identical suffix_logits shape",
        })
        return evidence


def _model_metadata(path: str) -> dict[str, Any]:
    root = Path(path).resolve()
    config = root / "config.json"
    return {"path": str(root), "config_sha256": _sha256_bytes(config.read_bytes())
            if config.exists() else None}


def validate_checkpoint_identity(checkpoint: Mapping[str, Any], source_model: str,
                                 receiver_model: str, source: GPUDecoder,
                                 target: GPUDecoder, framing: ChatFraming,
                                 *, plain_text: bool) -> dict[str, Any]:
    """Fail closed on the training weights and receiver framing/protocol."""
    identity = checkpoint.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("folded checkpoint lacks training identity")
    current_source = _model_identity(source_model, source)
    current_receiver = _model_identity(receiver_model, target)
    if identity.get("sender") != current_source:
        raise ValueError("folded checkpoint sender identity differs from loaded weights")
    if identity.get("receiver") != current_receiver:
        raise ValueError("folded checkpoint receiver identity differs from loaded weights")
    protocol = identity.get("protocol")
    expected = {"front": list(framing.front), "back": list(framing.back),
                "plain_text": plain_text, "separator": "\n\n"}
    if not isinstance(protocol, Mapping) or any(
            list(protocol.get(key, ())) != value for key, value in expected.items()
            if key in {"front", "back"}):
        raise ValueError("folded checkpoint receiver framing differs from loaded tokenizer")
    if bool(protocol.get("plain_text", False)) != plain_text:
        raise ValueError("folded checkpoint plain-text protocol differs from latency run")
    if protocol.get("separator") != expected["separator"]:
        raise ValueError("folded checkpoint question separator differs from latency protocol")
    return {"matched": True, "sender": current_source, "receiver": current_receiver,
            "protocol": dict(protocol), "expected_framing_protocol": expected}


def _load_models(args: argparse.Namespace) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    try:
        from transformers import MistralCommonBackend
        receiver_tokenizer = MistralCommonBackend.from_pretrained(
            args.receiver_model, local_files_only=True)
    except (ImportError, AttributeError):
        receiver_tokenizer = AutoTokenizer.from_pretrained(
            args.receiver_model, local_files_only=True, use_fast=True)
    source_tokenizer = AutoTokenizer.from_pretrained(
        args.source_model, local_files_only=True, use_fast=True)
    common = {"local_files_only": True, "torch_dtype": torch.bfloat16,
              "attn_implementation": args.backend}
    source = AutoModelForCausalLM.from_pretrained(
        args.source_model, device_map={"": args.source_device}, **common)
    receiver = AutoModelForImageTextToText.from_pretrained(
        args.receiver_model, device_map={"": args.target_device}, **common)
    source_backend = validate_loaded_backend(
        source, args.backend, allow_protocol_deviation=args.allow_protocol_deviation)
    receiver_backend = validate_loaded_backend(
        receiver, args.backend, allow_protocol_deviation=args.allow_protocol_deviation)
    loaded = {"source_backend": source_backend, "receiver_backend": receiver_backend,
              "source_dtype": str(next(source.parameters()).dtype),
              "receiver_dtype": str(next(receiver.parameters()).dtype)}
    if loaded["source_dtype"] != "torch.bfloat16" or loaded["receiver_dtype"] != "torch.bfloat16":
        raise RuntimeError("latency protocol requires actual BF16 source and receiver weights")
    return source, receiver, source_tokenizer, receiver_tokenizer, loaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--receiver-model", required=True)
    parser.add_argument("--folded-checkpoint", type=Path, required=True)
    parser.add_argument("--public-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--backend", default="flash_attention_2")
    parser.add_argument("--lengths", default=",".join(str(value) for value in PAPER_LENGTHS))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--question", default="Summarize the preceding article in one sentence.")
    parser.add_argument("--plain-text", action="store_true")
    parser.add_argument("--allow-protocol-deviation", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.warmups < 1:
        raise ValueError("Appendix E protocol requires at least one matched-input warmup")
    if args.plain_text and not args.allow_protocol_deviation:
        raise ValueError("plain-text framing is a declared protocol deviation")
    if args.batch_size != 2 or args.repetitions != 3:
        if not args.allow_protocol_deviation:
            raise ValueError("paper protocol requires batch size 2 and median of 3 runs")
    lengths = tuple(int(value) for value in args.lengths.split(",") if value.strip())
    if lengths != PAPER_LENGTHS and not args.allow_protocol_deviation:
        raise ValueError(f"paper protocol requires lengths {PAPER_LENGTHS}")
    source_device, target_device = torch.device(args.source_device), torch.device(args.target_device)
    runtime = validate_runtime(source_device, target_device, args.backend,
                               allow_protocol_deviation=args.allow_protocol_deviation)
    if runtime["protocol_deviations"]:
        raise RuntimeError("latency measurements require two NVLink-connected H100 80GB GPUs "
                           "with FlashAttention-2")
    (source_model, receiver_model, source_tokenizer, receiver_tokenizer,
     loaded_models) = _load_models(args)
    if (loaded_models["source_backend"] != "flash_attention_2"
            or loaded_models["receiver_backend"] != "flash_attention_2"):
        raise RuntimeError("native control and latency runs require loaded FlashAttention-2")
    framing = ChatFraming.build(receiver_tokenizer, plain_text=args.plain_text)
    public_rows = load_public_rows(args.public_data)
    fixture, fixture_metadata = build_latency_fixture(
        public_rows, receiver_tokenizer, framing, lengths, args.question,
        batch_size=args.batch_size)
    _write_jsonl(args.output_dir / "table4-fixture.jsonl", fixture)
    _atomic_json(args.output_dir / "table4-fixture.metadata.json", fixture_metadata)

    checkpoint = torch.load(args.folded_checkpoint, map_location="cpu", weights_only=True)
    source, target = GPUDecoder(source_model), GPUDecoder(receiver_model)
    matched_identity = validate_checkpoint_identity(
        checkpoint, args.source_model, args.receiver_model, source, target, framing,
        plain_text=args.plain_text)
    mapper = FoldedBatchMapper(checkpoint, target_device, torch.bfloat16)
    benchmark = Table4Benchmark(source, target, mapper, source_tokenizer,
                                receiver_tokenizer, framing)
    checkpoint_binding = {"path": str(args.folded_checkpoint.resolve()),
                          "sha256": _sha256_bytes(args.folded_checkpoint.read_bytes())}
    control_path = args.output_dir / "native-raw-reconstruction-control.json"
    control_binding = {
        "paper": "arXiv:2609.32259v2 Appendix E.1",
        "reference": "native split cache; identical suffix execution shape",
        "source_model": _model_metadata(args.source_model),
        "receiver_model": _model_metadata(args.receiver_model),
        "folded_checkpoint": checkpoint_binding,
        "folded_checkpoint_identity": matched_identity,
        "framing_protocol": {"front": list(framing.front), "back": list(framing.back),
                             "plain_text": args.plain_text, "separator": "\n\n"},
        "backend_requested": args.backend,
        "loaded_models": loaded_models,
        "runtime": runtime,
        "dtype_required": "torch.bfloat16",
        "batch_size": args.batch_size,
        "receiver_article_lengths": list(lengths),
        "gates": {"mean_full_vocab_kl_max": CONTROL_MAX_MEAN_KL,
                  "max_logit_delta_max": CONTROL_MAX_LOGIT_DELTA,
                  "suffix_wide_exact_argmax": True,
                  "native_and_reconstructed_exact_cache_advancement": True},
    }
    _atomic_json(control_path, {"partial": True, "binding": control_binding,
                                "controls": []})
    grouped = {length: sorted(
        [row for row in fixture if row["construction"]["target_receiver_article_tokens"] == length],
        key=lambda row: row["construction"]["table4_batch_index"])
        for length in lengths}
    results, native_controls = [], []
    for length in lengths:
        rows = grouped[length]
        source_raw, setup_tokens = benchmark.prepare_source(rows)
        before = source_cache_signature(source_raw)
        try:
            control = benchmark.native_raw_reconstruction_control(rows)
        except Exception as error:
            _atomic_json(control_path, {
                "partial": True, "binding": control_binding,
                "controls": native_controls,
                "failure": {"receiver_article_tokens": length,
                            "type": type(error).__name__, "message": str(error),
                            "traceback": traceback.format_exc()},
            })
            raise
        native_controls.append(control)
        _atomic_json(control_path, {
            "partial": len(native_controls) != len(lengths),
            "binding": control_binding, "controls": native_controls})
        if not control["passed"]:
            raise RuntimeError(
                f"native raw-cache reconstruction control failed at {length} tokens")
        memory_estimate = target_live_memory_estimate(
            source_raw, target, mapper, len(rows), length, len(framing.front))
        target_total_memory = torch.cuda.get_device_properties(target.device).total_memory
        memory_estimate["target_device_total_memory"] = target_total_memory
        if memory_estimate["total_excluding_attention_workspace_and_allocator"] > int(
                target_total_memory * 0.85):
            raise RuntimeError("estimated live tensors exceed 85% of target GPU memory before "
                               "FlashAttention workspace/allocator overhead")
        transfer_runs, native_runs, fresh_runs, run_order = [], [], [], []
        for repetition, order in enumerate(measurement_order(args.repetitions)):
            run_order.append({"repetition": repetition, "order": list(order)})
            for method in order:
                function = (lambda: benchmark.transfer_once(rows, source_raw)) \
                    if method == "transfer" else (lambda: benchmark.native_once(rows))
                for _ in range(args.warmups):
                    function()
                measured = run_with_cuda_peak(
                    (lambda mark: benchmark.transfer_once(rows, source_raw, mark))
                    if method == "transfer"
                    else (lambda mark: benchmark.native_once(rows, mark)),
                    benchmark.devices, target.device)
                measured["repetition"] = repetition
                measured["method_order"] = list(order)
                measured["matched_input_warmups_immediately_before"] = args.warmups
                (transfer_runs if method == "transfer" else native_runs).append(measured)
            for _ in range(args.warmups):
                benchmark.fresh_source_once(rows)
            fresh = run_with_cuda_peak(
                lambda mark: benchmark.fresh_source_once(rows, mark),
                benchmark.devices, target.device)
            fresh["repetition"] = repetition
            fresh["matched_input_warmups_immediately_before"] = args.warmups
            fresh_runs.append(fresh)
        after = source_cache_signature(source_raw)
        if before != after:
            raise RuntimeError("primary source cache was mutated or consumed")
        transfer_median = median_total_run(transfer_runs)
        native_median = median_total_run(native_runs)
        results.append({
            "receiver_article_tokens": length,
            "source_token_lengths": [len(ids) for ids in setup_tokens["source_ids"]],
            "receiver_article_token_lengths": [len(ids) for ids in setup_tokens["receiver_ids"]],
            "transfer": {"raw_runs": transfer_runs, "median_run": transfer_median},
            "native": {"raw_runs": native_runs, "median_run": native_median},
            "fresh_source_inclusive_diagnostic": {
                "raw_runs": fresh_runs, "median_run": median_total_run(fresh_runs)},
            "speedup": float(native_median["total_ms"]) / float(transfer_median["total_ms"]),
            "measurement_order": run_order,
            "median_additional_receiver_peak_allocated_bytes": {
                "transfer": transfer_median["receiver_memory"]["additional_peak_allocated_bytes"],
                "native": native_median["receiver_memory"]["additional_peak_allocated_bytes"],
            },
            "median_absolute_receiver_peak_allocated_bytes": {
                "transfer": transfer_median["receiver_memory"]["absolute_peak_allocated_bytes"],
                "native": native_median["receiver_memory"]["absolute_peak_allocated_bytes"],
            },
            "source_cache_reusable": True, "source_cache_before": before,
            "source_cache_after": after,
            "target_live_memory_estimate": memory_estimate,
        })
        _atomic_json(args.output_dir / "table4-latency.json", {"partial": True, "results": results})

    try:
        import transformers
        transformers_version = transformers.__version__
    except ImportError:
        transformers_version = None
    try:
        import flash_attn
        flash_version = flash_attn.__version__
    except ImportError:
        flash_version = None
    metadata = {
        "format": "heterofold-table4-latency-v1",
        "paper_boundary": {
            "article_lengths_exclude_question_options_and_chat": True,
            "source_prefill_excluded_from_primary_transfer": True,
            "primary_transfer_includes": ["receiver tokenization", "token alignment",
                "GPU-to-GPU payload", "folded mapping", "native cache construction",
                "receiver chat front", "question through first receiver logit"],
            "native_includes": "tokenization/template plus full native prefill through first logit",
            "subsequent_decoding_excluded": True,
            "cuda_graphs": False,
            "hidden_target_article_prefill": False,
            "cache_lifetime": "one newly constructed receiver cache per repetition",
        },
        "batch_size": args.batch_size, "warmups": args.warmups,
        "repetitions": args.repetitions, "summary": "actual median-total run",
        "dtype": "torch.bfloat16", "mapper_runtime_dtype": "torch.bfloat16",
        "folded_map_storage": mapper.storage_metadata(),
        "storage_protocol_deviations": ([
            "folded checkpoint is not stored as BF16; maps are explicitly cast once at load"
        ] if mapper.storage_metadata()["checkpoint_cast_at_load"] else []),
        "backend_requested": args.backend,
        "loaded_models": loaded_models,
        "torch_version": torch.__version__, "transformers_version": transformers_version,
        "flash_attn_version": flash_version, "cuda_version": torch.version.cuda,
        "runtime": runtime,
        "folded_checkpoint_identity": matched_identity,
        "source_model": _model_metadata(args.source_model),
        "receiver_model": _model_metadata(args.receiver_model),
        "folded_checkpoint": checkpoint_binding,
        "public_data": {"path": str(args.public_data.resolve()),
                        "sha256": _sha256_bytes(args.public_data.read_bytes())},
        "fixture_metadata": fixture_metadata,
        "protocol_deviations": [
            "Synthetic controlled-length fixture uses ordered repetition of public calibration "
            "contexts because the paper does not publish its selected QuALITY article IDs.",
            *(["Plain-text framing was explicitly requested and deviates from native chat framing."]
              if args.plain_text else []),
        ],
        "native_raw_reconstruction_controls": native_controls,
        "results": results,
    }
    _atomic_json(args.output_dir / "table4-latency.json", metadata)


if __name__ == "__main__":
    main()
