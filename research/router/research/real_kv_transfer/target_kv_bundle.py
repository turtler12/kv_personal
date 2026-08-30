"""Build real-data bundles for the gated 0.6B target-KV proposer.

The input cache is the 32B ``source/train`` sharded safetensors capture from the
32B->8B campaign. It may contain all examples in its batch dimension, or one
subdirectory per sample ID. Keys are treated as post-RoPE and are normalized
with :class:`QwenRotaryAdapter` at the exact capture positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from .cache_capture import load_cache_safetensors
from .cache_adapter import to_legacy_cache
from .modeling import PinnedCheckpoint, QWEN3_0P6B, QwenRotaryAdapter, load_pinned_checkpoint

QWEN3_32B = PinnedCheckpoint(
    model_id="Qwen/Qwen3-32B",
    revision="9216db5781bf21249d130ec9da846c4624c16137",
    expected_layers=64,
    expected_kv_heads=8,
    expected_head_dim=128,
)
QWEN3_8B = PinnedCheckpoint(
    model_id="Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    expected_layers=36,
    expected_kv_heads=8,
    expected_head_dim=128,
)
_DRAFT_CHECKPOINTS = {"0.6b": QWEN3_0P6B, "8b": QWEN3_8B}
BUNDLE_FORMAT_VERSION = 2


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_samples(path: Path, split: str = "selection") -> list[dict[str, Any]]:
    raw = json.loads(path.read_text())
    samples = raw.get(split, raw)
    if not isinstance(samples, list) or not samples:
        raise ValueError("sample_ids.json must contain a non-empty selection list")
    for sample in samples:
        if not isinstance(sample.get("token_ids"), list) or not sample["token_ids"]:
            raise ValueError("every selected sample must contain token_ids")
    return samples


def capture_positions(length: int, stride: int, offset: int = 0) -> torch.Tensor:
    if stride <= 0 or offset < 0:
        raise ValueError("stride must be positive and offset non-negative")
    return torch.arange(offset, length, stride, dtype=torch.long)


def _model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


def _load_capture_file(path: Path, expected_layers: int = 64) -> tuple[Any, ...]:
    """Load the campaign's one-file-per-example cache.v1 artifact."""
    from safetensors.torch import load_file
    from .cache_capture import CacheLayer

    tensors = load_file(path, device="cpu")
    layers = []
    for layer_index in range(expected_layers):
        key_name = f"layers.{layer_index}.key"
        value_name = f"layers.{layer_index}.value"
        if key_name not in tensors or value_name not in tensors:
            raise ValueError(f"{path} is missing {key_name} or {value_name}")
        keys, values = tensors[key_name], tensors[value_name]
        if keys.ndim != 4 or keys.shape != values.shape:
            raise ValueError(f"{path} layer {layer_index} has invalid K/V geometry")
        layers.append(CacheLayer(keys, values))
    if len(tensors) != expected_layers * 2:
        raise ValueError(f"{path} contains unexpected tensors")
    return tuple(layers)


def _capture_file_for_sample(cache_dir: Path, index: int, sample: dict[str, Any]) -> Path | None:
    """Resolve a flat capture by immutable example identity, not filename order."""
    from safetensors import safe_open

    expected_id = sample.get("exact_id")
    expected_hash = sample.get("token_hash")
    for path in sorted(cache_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as handle:
            metadata = handle.metadata() or {}
        if expected_id is not None and metadata.get("exact_id") != expected_id:
            continue
        if expected_hash is not None and metadata.get("token_hash") != expected_hash:
            raise ValueError(f"capture token hash mismatch for {expected_id}")
        return path
    fallback = cache_dir / f"{index:05d}.safetensors"
    return fallback if expected_id is None and fallback.is_file() else None


def _cache_for_example(cache_dir: Path, index: int, count: int, sample: dict[str, Any]) -> tuple[Any, ...]:
    capture_file = _capture_file_for_sample(cache_dir, index, sample)
    if capture_file is not None:
        return _load_capture_file(capture_file)
    candidate = cache_dir / f"{index:05d}"
    layers = load_cache_safetensors(candidate if candidate.is_dir() else cache_dir, expected_layers=64)
    batch = layers[0].keys.shape[0]
    if candidate.is_dir():
        if batch != 1:
            raise ValueError(f"per-example cache {candidate} must have batch size one")
        return layers
    if batch != count:
        raise ValueError(f"cache batch {batch} does not match {count} selected samples")
    from .cache_capture import CacheLayer
    return tuple(CacheLayer(layer.keys[index:index + 1], layer.values[index:index + 1]) for layer in layers)


def build_bundles(
    *, sample_ids: Path, cache_dir: Path, output_dir: Path,
    draft_device: str, teacher_device: str, selected_layers: Sequence[int],
    capture_stride: int, capture_offset: int = 0, heldout_count: int = 1,
    dtype: str = "bfloat16", local_files_only: bool = False,
    sample_split: str = "selection", draft_checkpoint: PinnedCheckpoint = QWEN3_0P6B,
    on_policy_prompt_tokens: int = 0, on_policy_new_tokens: int = 0,
) -> dict[str, Any]:
    """Capture immutable per-example bundles without retaining both LMs' outputs."""
    samples = read_samples(sample_ids, sample_split)
    if not 0 < heldout_count < len(samples):
        raise ValueError("heldout_count must leave at least one train example")
    if not selected_layers or min(selected_layers) < 0 or max(selected_layers) >= 64:
        raise ValueError("selected_layers must be valid Qwen3-32B layer indices")
    output_dir.mkdir(parents=True, exist_ok=True)
    draft = load_pinned_checkpoint(draft_checkpoint, torch_dtype=dtype, device_map={"": draft_device}, local_files_only=local_files_only)
    teacher = load_pinned_checkpoint(QWEN3_32B, torch_dtype=dtype, device_map={"": teacher_device}, local_files_only=local_files_only)
    draft.model.eval().requires_grad_(False)
    teacher.model.eval().requires_grad_(False)
    rotary = QwenRotaryAdapter(teacher.model)
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            token_ids = [int(x) for x in sample["token_ids"]]
            loss_start = 0
            if on_policy_new_tokens:
                if on_policy_prompt_tokens <= 0 or on_policy_prompt_tokens > len(token_ids):
                    raise ValueError("on-policy prompt length must fit every selected sample")
                token_ids = token_ids[:on_policy_prompt_tokens]
                teacher_prompt = torch.tensor([token_ids], device=_model_device(teacher.model))
                attention_mask = torch.ones_like(teacher_prompt)
                generated = teacher.model.generate(
                    teacher_prompt,
                    attention_mask=attention_mask,
                    do_sample=False,
                    min_new_tokens=on_policy_new_tokens,
                    max_new_tokens=on_policy_new_tokens,
                    use_cache=True,
                )
                token_ids = [int(x) for x in generated[0].tolist()]
                loss_start = on_policy_prompt_tokens - 1
            positions = capture_positions(len(token_ids), capture_stride, capture_offset)
            if not len(positions):
                raise ValueError(f"sample {index} has no capture positions")
            draft_tokens = torch.tensor([token_ids], device=_model_device(draft.model))
            teacher_tokens = torch.tensor([token_ids], device=_model_device(teacher.model))
            draft_out = draft.model(draft_tokens, output_hidden_states=True, use_cache=False, return_dict=True)
            teacher_out = teacher.model(teacher_tokens, use_cache=True, return_dict=True)
            if on_policy_new_tokens:
                from .cache_capture import CacheLayer
                cached = tuple(CacheLayer(keys, values) for keys, values in to_legacy_cache(teacher_out.past_key_values))
            else:
                cached = _cache_for_example(cache_dir, index, len(samples), sample)
            chosen = []
            pos_teacher = positions.to(_model_device(teacher.model))
            for layer_index in selected_layers:
                keys = cached[layer_index].keys.to(_model_device(teacher.model))
                values = cached[layer_index].values.to(_model_device(teacher.model))
                # Captures can be full sequence or already stride sampled.
                if keys.shape[2] == len(token_ids):
                    keys, values = keys[:, :, pos_teacher, :], values[:, :, pos_teacher, :]
                elif keys.shape[2] != len(positions):
                    raise ValueError(f"layer {layer_index} sequence length is neither full nor stride sampled")
                keys = rotary.strip_keys(keys, pos_teacher, layer_index)
                chosen.append(torch.stack((keys, values), dim=1).cpu())
            path = output_dir / f"example-{index:05d}.pt"
            torch.save({
                "draft_hidden": draft_out.hidden_states[-1][:, positions.to(draft_tokens.device), :].cpu(),
                "target_kv": torch.stack(chosen, dim=1),
                "teacher_logits": teacher_out.logits[:, positions.to(teacher_tokens.device), :].cpu(),
                "block_mask": positions.ge(loss_start).unsqueeze(0),
                "sample_index": torch.tensor(index),
                "capture_positions": positions,
            }, path)
            rows.append({"path": path.name, "sha256": _sha256(path), "sample_index": index,
                         "exact_id": sample.get("exact_id"), "tokens": len(token_ids),
                         "capture_positions": positions.tolist(),
                         "split": "heldout" if index >= len(samples) - heldout_count else "train"})
    manifest = {
        "format_version": BUNDLE_FORMAT_VERSION, "rope_stripped": True,
        "sample_ids": str(sample_ids), "sample_ids_sha256": _sha256(sample_ids),
        "source_cache_dir": str(cache_dir), "sample_split": sample_split, "capture_stride": capture_stride,
        "on_policy_prompt_tokens": on_policy_prompt_tokens,
        "on_policy_new_tokens": on_policy_new_tokens,
        "capture_offset": capture_offset, "selected_target_layers": list(selected_layers),
        "draft": {"model_id": draft_checkpoint.model_id, "revision": draft_checkpoint.revision, "device": draft_device},
        "teacher": {"model_id": QWEN3_32B.model_id, "revision": QWEN3_32B.revision, "device": teacher_device},
        "examples": rows,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for split in ("train", "heldout"):
        split_manifest = {**manifest, "examples": [row for row in rows if row["split"] == split], "split": split}
        (output_dir / f"{split}-manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def cli(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-ids", type=Path, required=True)
    p.add_argument("--source-train-kv", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--draft-device", default="cuda:1")
    p.add_argument("--teacher-device", default="cuda:0")
    p.add_argument("--selected-layers", default="20,42,63")
    p.add_argument("--capture-stride", type=int, default=8)
    p.add_argument("--capture-offset", type=int, default=0)
    p.add_argument("--heldout-count", type=int, default=1)
    p.add_argument("--sample-split", choices=("selection", "train"), default="selection")
    p.add_argument("--draft-size", choices=tuple(_DRAFT_CHECKPOINTS), default="0.6b")
    p.add_argument("--on-policy-prompt-tokens", type=int, default=0)
    p.add_argument("--on-policy-new-tokens", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args(argv)
    manifest = build_bundles(sample_ids=a.sample_ids, cache_dir=a.source_train_kv,
        output_dir=a.output_dir, draft_device=a.draft_device, teacher_device=a.teacher_device,
        selected_layers=tuple(int(x) for x in a.selected_layers.split(",")), capture_stride=a.capture_stride,
        capture_offset=a.capture_offset, heldout_count=a.heldout_count, dtype=a.dtype,
        local_files_only=a.local_files_only, sample_split=a.sample_split,
        draft_checkpoint=_DRAFT_CHECKPOINTS[a.draft_size],
        on_policy_prompt_tokens=a.on_policy_prompt_tokens,
        on_policy_new_tokens=a.on_policy_new_tokens)
    print(json.dumps({"manifest": str(a.output_dir / "manifest.json"), "examples": len(manifest["examples"])}))
    return 0

if __name__ == "__main__":
    raise SystemExit(cli())
