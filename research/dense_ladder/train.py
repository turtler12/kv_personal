"""Bounded staged training for the expanded Qwen KV-transfer ladder.

The ladder pilot deliberately never keeps sender and receiver language models
resident together.  Phase I consumes offline sender/receiver content-cache
records.  Phase II consumes offline sender content caches while only the
receiver model is loaded.  These reduced-budget runs are labelled as pilots
and are not interchangeable with the 30k/2k paper replication.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, TypeAlias

import torch
from torch import Tensor

from dense_latent_replication.modeling import (
    CachePair,
    DenseLatentAdapter,
    DenseLatentGeometry,
    LegacyCache,
    apply_rope,
)
from dense_latent_replication.runtime import content_to_cache, suffix_hidden
from dense_latent_replication.train import trace_cross_entropy


CacheLoader: TypeAlias = Callable[[Mapping[str, Any]], Any]

_REQUIRED_PROVENANCE = {
    "source_model_revision",
    "target_model_revision",
    "prompt_protocol",
    "source_cache_manifest_sha256",
}
_REQUIRED_PHASE2_PROVENANCE = {"phase1_checkpoint_sha256", "phase1_steps_actual"}


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tensor_state_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _validate_provenance(provenance: Mapping[str, Any], *, phase: str) -> dict[str, Any]:
    missing = _REQUIRED_PROVENANCE - set(provenance)
    if phase == "phase1" and "target_cache_manifest_sha256" not in provenance:
        missing.add("target_cache_manifest_sha256")
    if phase == "phase2":
        missing.update(_REQUIRED_PHASE2_PROVENANCE - set(provenance))
    if missing:
        raise ValueError(f"missing staged-cache provenance fields: {sorted(missing)}")
    result = dict(provenance)
    for name in sorted(_REQUIRED_PROVENANCE | {"target_cache_manifest_sha256"}):
        if name in result and not str(result[name]).strip():
            raise ValueError(f"empty provenance field: {name}")
    return result


def _record_value(record: Any, *names: str) -> Any:
    if isinstance(record, Mapping):
        for name in names:
            if name in record:
                return record[name]
    for name in names:
        if hasattr(record, name):
            return getattr(record, name)
    return None


def _content(record: Any) -> Sequence[Any]:
    value = _record_value(record, "content", "layers", "cache")
    if value is None:
        value = record
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("cache loader must return a non-empty layer sequence")
    return value


def _pair(value: Any, layer: int) -> CachePair:
    if isinstance(value, Mapping):
        key, item = value.get("key"), value.get("value")
    else:
        try:
            key, item = value
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cache layer {layer} must contain one key/value pair") from exc
    if not isinstance(key, Tensor) or not isinstance(item, Tensor):
        raise TypeError(f"cache layer {layer} key/value must be tensors")
    return key, item


def _cache_on_device(
    record: Any,
    device: torch.device,
    *,
    seq_cap: int,
    exact_length: bool = False,
) -> LegacyCache:
    if seq_cap <= 0:
        raise ValueError("sequence cap must be positive")
    result: list[CachePair] = []
    original_length: int | None = None
    for layer, raw_pair in enumerate(_content(record)):
        key, value = _pair(raw_pair, layer)
        if key.ndim == 3:
            key = key.unsqueeze(0)
        if value.ndim == 3:
            value = value.unsqueeze(0)
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
            raise ValueError(f"cache layer {layer} must have matching [B,G,S,D] tensors")
        if original_length is None:
            original_length = int(key.shape[-2])
        if key.shape[-2] != original_length:
            raise ValueError("all cache layers must have the same sequence length")
        if exact_length and key.shape[-2] > seq_cap:
            raise ValueError(
                f"phase2 source cache has {key.shape[-2]} tokens, exceeding cap {seq_cap}"
            )
        key = key[..., :seq_cap, :].to(device=device, dtype=torch.float32)
        value = value[..., :seq_cap, :].to(device=device, dtype=torch.float32)
        result.append((key, value))
    return tuple(result)


def _angles(record: Any, device: torch.device, length: int) -> tuple[Tensor, Tensor]:
    cos = _record_value(record, "cos")
    sin = _record_value(record, "sin")
    rope = _record_value(record, "rope")
    if (cos is None or sin is None) and rope is not None:
        cos = _record_value(rope, "cos")
        sin = _record_value(rope, "sin")
    if not isinstance(cos, Tensor) or not isinstance(sin, Tensor):
        raise ValueError("Phase I target cache record requires exact receiver RoPE cos/sin")
    if cos.shape != sin.shape:
        raise ValueError("receiver RoPE cos/sin shapes differ")
    return (
        cos[..., :length, :].to(device=device, dtype=torch.float32),
        sin[..., :length, :].to(device=device, dtype=torch.float32),
    )


def _autocast(device: torch.device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _phase1_loss(mapped: LegacyCache, native: LegacyCache, cos: Tensor, sin: Tensor) -> Tensor:
    if len(mapped) != len(native):
        raise ValueError("mapped and native receiver layer counts differ")
    total = torch.zeros((), device=mapped[0][0].device, dtype=torch.float32)
    for layer, ((mapped_key, mapped_value), (native_key, native_value)) in enumerate(
        zip(mapped, native, strict=True)
    ):
        if mapped_key.shape != native_key.shape or mapped_value.shape != native_value.shape:
            raise ValueError(f"mapped/native geometry differs at receiver layer {layer}")
        total = total + (
            apply_rope(mapped_key.float(), cos, sin)
            - apply_rope(native_key.float(), cos, sin)
        ).square().sum()
        total = total + (mapped_value.float() - native_value.float()).square().sum()
    return total


def _checkpointed_adapter_forward(
    adapter: DenseLatentAdapter, source: LegacyCache
) -> LegacyCache:
    """Run the large adapter without retaining its MLP intermediates.

    Non-reentrant checkpointing supports frozen cache inputs: adapter parameters
    still receive gradients when the closure is recomputed during backward.
    Flattening the cache makes every tensor an explicit checkpoint input and
    avoids relying on nested-container handling across PyTorch versions.
    """
    from torch.utils.checkpoint import checkpoint

    flattened = tuple(tensor for pair in source for tensor in pair)

    def forward(*inputs: Tensor) -> tuple[Tensor, ...]:
        pairs = tuple(
            (inputs[index], inputs[index + 1]) for index in range(0, len(inputs), 2)
        )
        mapped = adapter(pairs)
        return tuple(tensor for pair in mapped for tensor in pair)

    outputs = checkpoint(forward, *flattened, use_reentrant=False)
    return tuple(
        (outputs[index], outputs[index + 1]) for index in range(0, len(outputs), 2)
    )


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, default=str) + "\n")


def _save_checkpoint(
    path: Path,
    *,
    stage: str,
    step: int,
    adapter: DenseLatentAdapter,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    metadata: Mapping[str, Any],
    device: torch.device,
) -> None:
    payload = {
        "schema": "dense-ladder-staged-pilot-checkpoint.v1",
        "stage": stage,
        "step": step,
        "metadata": dict(metadata),
        "adapter": adapter.state_dict(),
        "optimizer": optimizer.state_dict(),
        "python_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    _write_json(
        path.with_suffix(".json"),
        {"stage": stage, "step": step, "file": str(path), "bytes": path.stat().st_size},
    )


def _save_adapter_export(
    path: Path,
    *,
    stage: str,
    step: int,
    adapter: DenseLatentAdapter,
    metadata: Mapping[str, Any],
) -> None:
    """Atomically save inference/next-stage weights without optimizer state."""
    payload = {
        "schema": "dense-ladder-staged-pilot-adapter.v1",
        "stage": stage,
        "step": step,
        "metadata": dict(metadata),
        "adapter": adapter.state_dict(),
    }
    if path.exists():
        existing = torch.load(path, map_location="cpu", weights_only=False)
        for field in ("schema", "stage", "step", "metadata"):
            if existing.get(field) != payload[field]:
                raise ValueError(f"existing adapter export {field} mismatch: {path}")
        existing_state = existing.get("adapter")
        if not isinstance(existing_state, Mapping):
            raise ValueError(f"existing adapter export has no state dictionary: {path}")
        current_state = payload["adapter"]
        if set(existing_state) != set(current_state):
            raise ValueError(f"existing adapter export parameter names changed: {path}")
        for name, current in current_state.items():
            if not torch.equal(existing_state[name], current.detach().cpu()):
                raise ValueError(f"existing adapter export parameter changed: {path} ({name})")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _restore_checkpoint(
    path: Path,
    *,
    adapter: DenseLatentAdapter,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    metadata: Mapping[str, Any],
    device: torch.device,
) -> int:
    value = torch.load(path, map_location=device, weights_only=False)
    if value.get("metadata") != dict(metadata):
        raise ValueError(f"checkpoint metadata mismatch: {path}")
    adapter.load_state_dict(value["adapter"], strict=True)
    optimizer.load_state_dict(value["optimizer"])
    rng.setstate(value["python_rng"])
    torch.set_rng_state(value["torch_rng"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state_all([item.cpu() for item in value["cuda_rng"]])
    return int(value["step"])


def _validate_common(
    rows: Sequence[Mapping[str, Any]], steps: int, checkpoint_every: int
) -> None:
    if not rows:
        raise ValueError("training rows must not be empty")
    if steps <= 0:
        raise ValueError("training steps must be positive")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")


def train_phase1(
    geometry: DenseLatentGeometry,
    source_loader: CacheLoader,
    target_loader: CacheLoader,
    rows: Sequence[Mapping[str, Any]],
    output: str | Path,
    *,
    steps: int = 256,
    device: str | torch.device = "cuda:0",
    lr: float = 1e-3,
    warmup_steps: int = 32,
    seq_cap: int = 256,
    checkpoint_every: int = 32,
    seed: int = 20261008,
    provenance: Mapping[str, Any],
    resume: bool = True,
) -> Path:
    """Train a pilot adapter from offline paired content caches.

    The target cache record must contain the receiver's saved RoPE ``cos`` and
    ``sin`` tensors.  Both mapped and native keys are rotated with those exact
    angles before applying the paper's summed reconstruction loss.
    """
    _validate_common(rows, steps, checkpoint_every)
    if lr <= 0 or warmup_steps < 0:
        raise ValueError("lr must be positive and warmup_steps non-negative")
    provenance_value = _validate_provenance(provenance, phase="phase1")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint = output_path / "phase1-latest.pt"

    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    adapter = DenseLatentAdapter(geometry, layer_chunk_size=4).to(target_device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.999)
    )
    metadata = {
        "schema": "dense-ladder-staged-pilot.v1",
        "study_class": "bounded_pilot_independent_of_30k_2k_paper_replication",
        "stage": "phase1",
        "geometry": asdict(geometry),
        "budget": {"steps": steps, "sequence_cap": seq_cap, "effective_batch": 1},
        "optimizer": {"name": "AdamW", "lr": lr, "warmup_steps": warmup_steps,
                      "weight_decay": 0.0, "betas": [0.9, 0.999]},
        "loss": "summed target-RoPE key MSE plus content value MSE",
        "sample_manifest_sha256": _canonical_sha256(list(rows)),
        "sample_count": len(rows),
        "seed": seed,
        "provenance": provenance_value,
    }
    _write_json(output_path / "phase1-metadata.json", metadata)

    start = 0
    if resume and checkpoint.exists():
        start = _restore_checkpoint(
            checkpoint, adapter=adapter, optimizer=optimizer, rng=rng,
            metadata=metadata, device=target_device
        )
    if start > steps:
        raise ValueError("checkpoint step exceeds requested Phase I budget")
    adapter.train()
    began = time.monotonic()
    for step in range(start + 1, steps + 1):
        row = rows[rng.randrange(len(rows))]
        source_record = source_loader(row)
        target_record = target_loader(row)
        source = _cache_on_device(source_record, target_device, seq_cap=seq_cap)
        native = _cache_on_device(target_record, target_device, seq_cap=seq_cap)
        length = int(native[0][0].shape[-2])
        if int(source[0][0].shape[-2]) != length:
            raise ValueError("paired sender/receiver caches have different token lengths")
        cos, sin = _angles(target_record, target_device, length)
        optimizer.zero_grad(set_to_none=True)
        current_lr = lr * min(1.0, step / max(1, warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        with _autocast(target_device):
            loss = _phase1_loss(adapter(source), native, cos, sin)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Phase I loss is not finite")
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        )
        if grad_norm <= 0:
            raise RuntimeError("Phase I adapter gradients are zero")
        optimizer.step()
        _append_jsonl(
            output_path / "phase1-metrics.jsonl",
            {"step": step, "loss": float(loss.detach()), "grad_norm": grad_norm,
             "lr": current_lr, "elapsed_seconds": time.monotonic() - began},
        )
        if step % checkpoint_every == 0 or step == steps:
            _save_checkpoint(
                checkpoint, stage="phase1", step=step, adapter=adapter,
                optimizer=optimizer, rng=rng, metadata=metadata, device=target_device
            )
    _save_adapter_export(
        output_path / "phase1-adapter.pt", stage="phase1", step=steps,
        adapter=adapter, metadata=metadata
    )
    return checkpoint


def _trace_ids(
    row: Mapping[str, Any], *, aware: bool | None = None
) -> tuple[list[int], list[int]]:
    if aware is True and "prompt_ids_aware" in row:
        prompt = row["prompt_ids_aware"]
    elif aware is False and "prompt_ids_unaware" in row:
        prompt = row["prompt_ids_unaware"]
    else:
        prompt = row.get("prompt_ids", row.get("receiver_prompt_ids"))
    trace = row.get("trace_ids", row.get("token_ids"))
    if not isinstance(prompt, Sequence) or isinstance(prompt, (str, bytes)) or not prompt:
        raise ValueError("Phase II trace row requires non-empty prompt_ids")
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)) or not trace:
        raise ValueError("Phase II trace row requires non-empty trace_ids")
    return [int(item) for item in prompt], [int(item) for item in trace]


def train_phase2(
    target: Any,
    tokenizer: Any,
    adapter: DenseLatentAdapter,
    source_loader: CacheLoader,
    traces: Sequence[Mapping[str, Any]],
    output: str | Path,
    *,
    steps: int = 32,
    device: str | torch.device | None = None,
    lr: float = 1e-4,
    source_seq_cap: int = 256,
    checkpoint_every: int = 8,
    seed: int = 20261008,
    provenance: Mapping[str, Any],
    resume: bool = True,
) -> Path:
    """Fine-tune an adapter with cached senders and one loaded target model."""
    _validate_common(traces, steps, checkpoint_every)
    if lr <= 0:
        raise ValueError("lr must be positive")
    provenance_value = _validate_provenance(provenance, phase="phase2")
    target_device = torch.device(device) if device is not None else _model_device(target)
    if _model_device(target) != target_device:
        raise ValueError("target model must already reside on the Phase II device")
    if any(parameter.requires_grad for parameter in target.parameters()):
        raise ValueError("target model must be frozen before staged Phase II")
    target.eval()
    adapter.to(target_device)
    initial_adapter_sha256 = _tensor_state_sha256(adapter)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint = output_path / "phase2-latest.pt"

    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.999),
        foreach=False
    )
    target_config = getattr(target, "config", None)
    tokenizer_record = {
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
    }
    metadata = {
        "schema": "dense-ladder-staged-pilot.v1",
        "study_class": "bounded_pilot_independent_of_30k_2k_paper_replication",
        "stage": "phase2",
        "geometry": asdict(adapter.geometry),
        "budget": {"steps": steps, "source_sequence_cap": source_seq_cap,
                   "effective_batch": 1},
        "optimizer": {"name": "AdamW", "lr": lr, "weight_decay": 0.0,
                      "betas": [0.9, 0.999], "foreach": False},
        "loss": "summed receiver-self teacher-trace cross entropy",
        "receiver_prompt_mix": "seeded 50/50 aware/unaware when both prompt variants exist",
        "adapter_activation_checkpointing": "non-reentrant full adapter recomputation",
        "receiver_layer_checkpointing": True,
        "sample_manifest_sha256": _canonical_sha256(list(traces)),
        "sample_count": len(traces),
        "initial_adapter_sha256": initial_adapter_sha256,
        "target_config": (
            target_config.to_dict() if hasattr(target_config, "to_dict") else str(target_config)
        ),
        "tokenizer": tokenizer_record,
        "seed": seed,
        "provenance": provenance_value,
    }
    _write_json(output_path / "phase2-metadata.json", metadata)

    start = 0
    if resume and checkpoint.exists():
        start = _restore_checkpoint(
            checkpoint, adapter=adapter, optimizer=optimizer, rng=rng,
            metadata=metadata, device=target_device
        )
    if start > steps:
        raise ValueError("checkpoint step exceeds requested Phase II budget")
    adapter.train()
    began = time.monotonic()
    for step in range(start + 1, steps + 1):
        row = traces[rng.randrange(len(traces))]
        aware = rng.random() < 0.5
        prompt, trace = _trace_ids(row, aware=aware)
        source = _cache_on_device(
            source_loader(row), target_device, seq_cap=source_seq_cap, exact_length=True
        )
        teacher_ids = torch.tensor(
            [prompt + trace[:-1]], dtype=torch.long, device=target_device
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast(target_device):
            mapped = _checkpointed_adapter_forward(adapter, source)
            cache = content_to_cache(target, mapped)
            hidden = suffix_hidden(target, teacher_ids, cache, checkpoint_layers=True)
            loss = trace_cross_entropy(
                target, hidden, len(prompt), trace, reduction="sum"
            )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Phase II loss is not finite")
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        )
        if grad_norm <= 0:
            raise RuntimeError("Phase II adapter gradients are zero")
        optimizer.step()
        _append_jsonl(
            output_path / "phase2-metrics.jsonl",
            {"step": step, "loss": float(loss.detach()), "grad_norm": grad_norm,
             "lr": lr, "aware": aware, "elapsed_seconds": time.monotonic() - began},
        )
        if step % checkpoint_every == 0 or step == steps:
            _save_checkpoint(
                checkpoint, stage="phase2", step=step, adapter=adapter,
                optimizer=optimizer, rng=rng, metadata=metadata, device=target_device
            )
    _save_adapter_export(
        output_path / "phase2-adapter.pt", stage="phase2", step=steps,
        adapter=adapter, metadata=metadata
    )
    return checkpoint


def load_adapter_checkpoint(
    checkpoint: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[DenseLatentAdapter, dict[str, Any]]:
    """Load staged weights without moving optimizer state onto the target GPU."""
    path = Path(checkpoint)
    if path.name in {"phase1-latest.pt", "phase2-latest.pt"}:
        export = path.with_name(path.name.replace("-latest.pt", "-adapter.pt"))
        if export.exists():
            path = export
    # Always deserialize on CPU.  A resume checkpoint can contain several GB
    # of AdamW state; mapping that payload to an already-full inference GPU is
    # both unnecessary and potentially fatal for 32B receivers.
    value = torch.load(path, map_location="cpu", weights_only=False)
    metadata = value.get("metadata")
    if not isinstance(metadata, Mapping) or metadata.get("schema") != "dense-ladder-staged-pilot.v1":
        raise ValueError("not a dense-ladder staged pilot checkpoint")
    geometry = DenseLatentGeometry(**metadata["geometry"])
    adapter = DenseLatentAdapter(geometry, layer_chunk_size=4).to(device)
    adapter.load_state_dict(value["adapter"], strict=True)
    adapter.eval()
    return adapter, dict(metadata)


# Short public spelling for orchestration/evaluation callers.
load_adapter = load_adapter_checkpoint
