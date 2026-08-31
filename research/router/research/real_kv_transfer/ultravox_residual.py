"""Bounded Ultravox 70B-to-8B gated-residual experiment.

The experiment is deliberately split into two sequential phases. ``capture-teacher``
uses both H100s for the sharded 70B model and saves frozen teacher trajectories.
``train-eval`` releases the 70B model, loads the 8B model on one H100, trains only
an exact-zero gated residual on samples 0-319, and evaluates only samples 320-383.
Samples 384-454 are rejected by construction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .cache_adapter import create_dynamic_cache
from .mapper import CacheLayer, load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import QwenRotaryAdapter
from .residual_rollout import (
    SameLayerLowRankKVResidual,
    _apply_residual_to_base,
    save_checkpoint,
    source_teacher_objective_loss,
)

TRAIN_INDICES = tuple(range(0, 320))
VALIDATION_INDICES = tuple(range(320, 384))
FORBIDDEN_FINAL_START = 384
SOURCE_LAYERS = 80
TARGET_LAYERS = 32
KV_HEADS = 8
HEAD_DIM = 128
KEY_RANK = 4
VALUE_RANK = 64
FEATURE_MODE = "mapper_source_base"
RESIDUAL_KIND = "gated"
SOURCE_PIN = (
    "fixie-ai/ultravox-v0_5-llama-3_3-70b@adbc4202680235e7d9b7666a5a6de3e666c36eec"
)
TARGET_PIN = (
    "fixie-ai/ultravox-v0_5-llama-3_1-8b@94aa77f70ca548e669ea61f737e159b2fddbb7f7"
)
CHOICES = ("A", "B", "C", "D")
TASK_ALIGNED_CHECKPOINT_STEPS = 80
TASK_ALIGNED_CYCLE_STEPS = len(TRAIN_INDICES)
RIDGE_VALIDATION_ARTIFACT = (
    "ridge-arms/normalized-k2-ridge-10-train0-319-eval320-383.json"
)


def progress(percent: int, message: str, **extra: object) -> None:
    print(
        "JCODE_PROGRESS "
        + json.dumps({"percent": percent, "message": message, **extra}, sort_keys=True),
        flush=True,
    )


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    campaign_root: Path
    output_dir: Path
    mapper_path: Path
    teacher_dir: Path
    source_cache_dir: Path | None = None
    steps: int = 80
    rollout_steps: int = 4
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 8
    weight_decay: float = 0.01
    native_anchor_weight: float = 0.05
    residual_scale: float = 0.3
    seed: int = 20260830
    device: str = "cuda:0"
    data_path: Path | None = None
    task_aligned_cycles: int = 1
    teacher_aux_weight: float = 0.1

    def validate(self) -> None:
        if self.steps <= 0 or self.rollout_steps <= 0:
            raise ValueError("steps and rollout_steps must be positive")
        if self.lr <= 0 or not 0 <= self.min_lr <= self.lr:
            raise ValueError("learning rates must satisfy 0 <= min_lr <= lr")
        if not 0 <= self.warmup_steps <= self.steps:
            raise ValueError("warmup_steps must be between zero and steps")
        if self.weight_decay < 0 or self.native_anchor_weight < 0:
            raise ValueError("weights must be non-negative")
        if self.residual_scale < 0:
            raise ValueError("residual_scale must be non-negative")
        if self.task_aligned_cycles <= 0:
            raise ValueError("task_aligned_cycles must be positive")
        if self.teacher_aux_weight < 0:
            raise ValueError("teacher_aux_weight must be non-negative")
        validate_split_indices(TRAIN_INDICES, VALIDATION_INDICES)


def validate_split_indices(train: Sequence[int], validation: Sequence[int]) -> None:
    if tuple(train) != TRAIN_INDICES:
        raise ValueError("training indices must be exactly 0-319")
    if tuple(validation) != VALIDATION_INDICES:
        raise ValueError("validation indices must be exactly 320-383")
    if set(train) & set(validation):
        raise ValueError("training and validation indices overlap")
    if max((*train, *validation)) >= FORBIDDEN_FINAL_START:
        raise ValueError("final indices 384-454 must never be opened")


def _install_awq_transformers_compat() -> bool:
    """Bridge the one symbol removed after AutoAWQ's last supported release.

    The pinned Ultravox remote module imports ``peft``, which imports the now
    deprecated AutoAWQ package even though this experiment does not quantize the
    model. AutoAWQ 0.2.9 expects the old name for Transformers' GELU-tanh class.
    Keeping this compatibility shim here avoids mutating the shared environment.
    """

    import transformers.activations as activations

    if hasattr(activations, "PytorchGELUTanh"):
        return False
    if not hasattr(activations, "GELUTanh"):
        raise RuntimeError("Transformers exposes neither GELUTanh compatibility class")
    activations.PytorchGELUTanh = activations.GELUTanh
    return True


def _load_validation_references(campaign_root: Path) -> dict[int, dict[str, object]]:
    """Load the validation-only ridge artifact, never the 455-row capture JSON."""

    path = campaign_root / RIDGE_VALIDATION_ARTIFACT
    payload = json.loads(path.read_text())
    expected = list(VALIDATION_INDICES)
    if payload.get("eval_indices") != expected:
        raise ValueError(
            "ridge reference artifact must contain exactly validation 320-383"
        )
    rows = payload.get("results")
    if not isinstance(rows, list):
        raise ValueError("ridge reference artifact has no results list")
    references = {int(row["index"]): row for row in rows}
    if list(references) != expected or len(rows) != len(expected):
        raise ValueError(
            "ridge reference rows must be ordered, unique validation 320-383"
        )
    return references


def residual_spec() -> dict[str, object]:
    return {
        "base_mode": "ridge",
        "feature_mode": FEATURE_MODE,
        "residual_kind": RESIDUAL_KIND,
        "key_rank": KEY_RANK,
        "value_rank": VALUE_RANK,
        "source_layers": SOURCE_LAYERS,
        "target_layers": TARGET_LAYERS,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "train_indices": [0, 319],
        "validation_indices": [320, 383],
        "forbidden_final_indices": [384, 454],
        "objective": "native70_teacher_kl_plus_native8_anchor",
    }


def config_payload(config: ExperimentConfig) -> dict[str, object]:
    """Return stable JSON-safe experiment configuration metadata."""

    payload = asdict(config)
    for name in (
        "campaign_root",
        "output_dir",
        "mapper_path",
        "teacher_dir",
        "source_cache_dir",
        "data_path",
    ):
        if payload[name] is not None:
            payload[name] = str(payload[name])
    return payload


def bounded_development_references(
    batches: Iterable[Sequence[object]],
) -> tuple[str, ...]:
    """Read exactly development rows 0-383, without requesting a prospective row."""

    references: list[str] = []
    for batch in batches:
        remaining = FORBIDDEN_FINAL_START - len(references)
        if remaining == 0:
            break
        if len(batch) > remaining:
            raise ValueError("reference batch crosses the forbidden final boundary")
        for value in batch:
            reference = str(value).strip().upper()
            if reference not in CHOICES:
                raise ValueError(f"invalid OpenBookQA reference {reference!r}")
            references.append(reference)
        if len(references) == FORBIDDEN_FINAL_START:
            break
    if len(references) != FORBIDDEN_FINAL_START:
        raise ValueError("expected exactly development references 0-383")
    return tuple(references)


def load_development_references(path: Path) -> tuple[str, ...]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)

    def batches() -> Iterable[Sequence[object]]:
        for batch in parquet.iter_batches(batch_size=64, columns=["reference"]):
            yield batch.column("reference").to_pylist()

    return bounded_development_references(batches())


def choice_token_ids(tokenizer: Any) -> tuple[int, ...]:
    ids = tuple(
        int(tokens[0])
        for choice in CHOICES
        if len(tokens := tokenizer.encode(choice, add_special_tokens=False)) == 1
    )
    if len(ids) != len(CHOICES) or len(set(ids)) != len(ids):
        raise ValueError("A/B/C/D must be unique single-token labels")
    return ids


def task_aligned_objective_loss(
    *,
    candidate_logits: Any,
    correct_token_id: int,
    teacher_logits: Any,
    native_logits: Any,
    teacher_aux_weight: float,
    native_anchor_weight: float,
) -> tuple[Any, dict[str, float]]:
    """First-token full-vocabulary label CE plus four-step KL auxiliaries."""

    import torch

    target = torch.tensor([correct_token_id], device=candidate_logits.device)
    label_ce = torch.nn.functional.cross_entropy(candidate_logits[:, 0, :].float(), target)
    candidate_log_probs = torch.nn.functional.log_softmax(candidate_logits.float(), dim=-1)
    teacher_kl = torch.nn.functional.kl_div(
        candidate_log_probs,
        torch.nn.functional.softmax(teacher_logits.float(), dim=-1),
        reduction="batchmean",
    )
    native_kl = torch.nn.functional.kl_div(
        candidate_log_probs,
        torch.nn.functional.softmax(native_logits.float(), dim=-1),
        reduction="batchmean",
    )
    loss = label_ce + teacher_aux_weight * teacher_kl + native_anchor_weight * native_kl
    return loss, {
        "loss": float(loss.detach().cpu()),
        "correct_label_full_vocab_ce": float(label_ce.detach().cpu()),
        "source_teacher_kl": float(teacher_kl.detach().cpu()),
        "native_8b_anchor_kl": float(native_kl.detach().cpu()),
    }


def checkpoint_stop_reason(
    *,
    step: int,
    correct: int,
    invalid_outputs: int,
    baseline_invalid_outputs: int,
    ridge_teacher_kl: float,
    residual_teacher_kl: float,
) -> str | None:
    """Apply the pre-registered 80-step task-aligned safety gates."""

    values = (ridge_teacher_kl, residual_teacher_kl)
    if not all(math.isfinite(value) for value in values):
        return "nonfinite"
    if invalid_outputs > baseline_invalid_outputs:
        return "added_invalid_outputs"
    if correct <= 54:
        return "accuracy_at_or_below_54_of_64"
    improvement = (ridge_teacher_kl - residual_teacher_kl) / max(ridge_teacher_kl, 1e-12)
    if step % TASK_ALIGNED_CHECKPOINT_STEPS == 0 and correct < 57 and improvement < 0.05:
        return "below_57_of_64_and_kl_improvement_under_5_percent"
    return None


def build_residual(
    torch: Any,
    *,
    input_dim: int,
    layers: int = TARGET_LAYERS,
    heads: int = KV_HEADS,
    head_dim: int = HEAD_DIM,
    key_rank: int = KEY_RANK,
    value_rank: int = VALUE_RANK,
    scale: float = 0.3,
) -> SameLayerLowRankKVResidual:
    return SameLayerLowRankKVResidual(
        torch=torch,
        layers=layers,
        heads=heads,
        head_dim=head_dim,
        input_dim=input_dim,
        rank=value_rank,
        key_rank=key_rank,
        value_rank=value_rank,
        kind="gated",
        scale=scale,
    )


def mapper_source_base_input_dim(
    artifact: Any, *, target_head_dim: int = HEAD_DIM
) -> int:
    """Return the feature width for ``mapper_source_base`` residuals.

    Each target-layer feature concatenates every source layer selected by that
    mapper with the ridge-mapped target base.  The ridge sweep is allowed to
    choose K=1, K=2, or K=4, so deriving this width from the locked artifact is
    required for both correctness and checkpoint reproducibility.
    """

    if target_head_dim <= 0:
        raise ValueError("target_head_dim must be positive")
    layer_maps = tuple(artifact.layer_maps)
    if not layer_maps:
        raise ValueError("mapper artifact must contain target layer maps")
    source_counts = {len(layer_map.source_layers) for layer_map in layer_maps}
    if 0 in source_counts:
        raise ValueError("mapper source layer selections must not be empty")
    if len(source_counts) != 1:
        raise ValueError("mapper must use one consistent K across target layers")
    source_head_dim = int(artifact.head_dim)
    if source_head_dim <= 0:
        raise ValueError("mapper source head_dim must be positive")
    k = source_counts.pop()
    return k * source_head_dim + target_head_dim


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _legacy(cache: Any) -> tuple[tuple[Any, Any], ...]:
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    if hasattr(cache, "layers"):
        return tuple((layer.keys, layer.values) for layer in cache.layers)
    return tuple(cache)


def _clone_dynamic(cache: Any) -> Any:
    return create_dynamic_cache(
        tuple((key.clone(), value.clone()) for key, value in _legacy(cache))
    )


def _extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def _load_content_cache(
    path: Path, layer_count: int, device: str
) -> tuple[tuple[CacheLayer, ...], Any]:
    from safetensors.torch import load_file

    tensors = load_file(path, device="cpu")
    layers = tuple(
        CacheLayer(
            tensors[f"layers.{index}.key_content"].to(device, non_blocking=True),
            tensors[f"layers.{index}.value"].to(device, non_blocking=True),
        )
        for index in range(layer_count)
    )
    return layers, tensors["boundary_token_id"].to(device)


def _target_post_rope_cache(
    content_layers: Sequence[CacheLayer], adapter: QwenRotaryAdapter, positions: Any
) -> tuple[CacheLayer, ...]:
    return tuple(
        CacheLayer(adapter.apply_keys(layer.keys, positions, index), layer.values)
        for index, layer in enumerate(content_layers)
    )


def _teacher_path(config: ExperimentConfig, index: int) -> Path:
    if index >= FORBIDDEN_FINAL_START:
        raise ValueError("refusing to address a final sample")
    return config.teacher_dir / f"sample-{index:03d}.safetensors"


def _load_teacher(config: ExperimentConfig, index: int, device: str) -> tuple[Any, Any]:
    from safetensors import safe_open
    from safetensors.torch import load_file

    path = _teacher_path(config, index)
    tensors = load_file(path, device=device)
    with safe_open(path, framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    if int(metadata.get("sample_index", "-1")) != index:
        raise ValueError(f"teacher sample metadata mismatch for {index}")
    logits = tensors["teacher_logits"]
    tokens = tensors["teacher_token_ids"]
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("teacher_logits must have shape [1, steps, vocab]")
    if tuple(tokens.shape) != (1, logits.shape[1]):
        raise ValueError("teacher_token_ids shape does not match teacher logits")
    if not tokens.equal(logits.argmax(dim=-1)):
        raise ValueError("teacher token IDs do not match teacher-logit argmax")
    if not logits.isfinite().all():
        raise ValueError("teacher logits contain non-finite values")
    return logits, tokens


def _existing_teacher_metadata(
    path: Path, config: ExperimentConfig, index: int
) -> None:
    """Fail closed instead of silently resuming an incompatible teacher artifact."""

    from safetensors import safe_open

    with safe_open(path, framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    expected = {
        "sample_index": str(index),
        "source_pin": SOURCE_PIN,
        "rollout_steps": str(config.rollout_steps),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"incompatible existing teacher artifact {path}: {mismatches}")


def _module_execution_device(module: Any) -> Any:
    """Return the concrete device used by an Accelerate-dispatched module.

    CPU-offloaded modules intentionally leave their parameters on ``meta`` and
    materialize them on the hook's execution device for each forward. Cache
    tensors must follow that execution device, not the placeholder parameter.
    """

    import torch

    pending = [getattr(module, "_hf_hook", None)]
    while pending:
        hook = pending.pop()
        if hook is None:
            continue
        execution_device = getattr(hook, "execution_device", None)
        if execution_device is not None:
            device = torch.device(execution_device)
            if device.type != "meta":
                return device
        pending.extend(getattr(hook, "hooks", ()))

    try:
        device = next(module.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("module has no parameters or Accelerate execution device") from exc
    if device.type == "meta":
        raise RuntimeError(
            "Accelerate-dispatched module has meta parameters but no concrete execution device"
        )
    return device


def _load_sharded_source_prefix(model: Any, path: Path) -> tuple[Any, Any, int]:
    """Load one bounded content-space source cache onto its owning 70B layers."""

    import torch
    from safetensors.torch import load_file

    tensors = load_file(path, device="cpu")
    language_model = model.language_model
    adapter = QwenRotaryAdapter(language_model)
    rotary_device = _module_execution_device(language_model.model.rotary_emb)
    prefix = int(tensors["layers.0.key_content"].shape[2])
    pairs = []
    for layer_index, decoder_layer in enumerate(language_model.model.layers):
        execution_device = _module_execution_device(decoder_layer)
        key_content = tensors[f"layers.{layer_index}.key_content"].to(rotary_device)
        positions = torch.arange(prefix, device=rotary_device)
        rotated_keys = adapter.apply_keys(key_content, positions, layer_index).to(
            execution_device
        )
        values = tensors[f"layers.{layer_index}.value"].to(execution_device)
        pairs.append((rotated_keys, values))
    embedding_device = _module_execution_device(language_model.model.embed_tokens)
    boundary = tensors["boundary_token_id"].to(embedding_device)
    return create_dynamic_cache(tuple(pairs)), boundary, prefix


def _lr(
    step: int, config: ExperimentConfig, *, total_steps: int | None = None
) -> float:
    effective_steps = config.steps if total_steps is None else total_steps
    if effective_steps <= 0:
        raise ValueError("total_steps must be positive")
    if config.warmup_steps and step <= config.warmup_steps:
        return config.lr * step / config.warmup_steps
    decay_steps = max(1, effective_steps - config.warmup_steps)
    phase = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
    return config.min_lr + 0.5 * (config.lr - config.min_lr) * (
        1 + math.cos(math.pi * phase)
    )


def training_progress_percent(step: int, total_steps: int) -> int:
    """Map a bounded training step to the reserved 8%-60% progress interval."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    bounded_step = min(total_steps, max(0, step))
    return 8 + int(52 * bounded_step / total_steps)


def _forced_logits(
    model: Any,
    cache: Sequence[CacheLayer],
    boundary: Any,
    forced_tokens: Any,
    *,
    requires_grad: bool,
) -> Any:
    import torch

    dynamic = create_dynamic_cache(tuple((layer.keys, layer.values) for layer in cache))
    prefix = int(cache[0].keys.shape[2])
    logits = []
    token = boundary
    context = torch.enable_grad() if requires_grad else torch.no_grad()
    with context:
        for step in range(int(forced_tokens.shape[1])):
            position = token.new_full((1,), prefix + step)
            output = model(
                input_ids=token,
                past_key_values=dynamic,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
            logits.append(output.logits[:, -1, :])
            dynamic = output.past_key_values
            token = forced_tokens[:, step : step + 1]
    return torch.stack(logits, dim=1)


def _greedy_tokens(
    model: Any,
    cache: Sequence[CacheLayer],
    boundary: Any,
    *,
    max_new_tokens: int,
    eos_token_id: int,
) -> list[int]:
    import torch

    dynamic = create_dynamic_cache(tuple((layer.keys, layer.values) for layer in cache))
    prefix = int(cache[0].keys.shape[2])
    token = boundary
    result: list[int] = []
    with torch.no_grad():
        for step in range(max_new_tokens):
            position = token.new_full((1,), prefix + step)
            output = model(
                input_ids=token,
                past_key_values=dynamic,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
            dynamic = output.past_key_values
            token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = int(token.item())
            result.append(token_id)
            if token_id == eos_token_id:
                break
    return result


def capture_teacher(config: ExperimentConfig) -> None:
    import torch
    import transformers
    from safetensors.torch import save_file

    config.validate()
    _install_awq_transformers_compat()
    config.teacher_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(config.campaign_root / "patched-70b")
    progress(2, "loading pinned sharded Ultravox 70B teacher")
    model = transformers.AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="balanced",
        max_memory={0: "78GiB", 1: "78GiB", "cpu": "400GiB"},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    rows_written = []
    for index in (*TRAIN_INDICES, *VALIDATION_INDICES):
        output_path = _teacher_path(config, index)
        if output_path.exists():
            _existing_teacher_metadata(output_path, config, index)
            rows_written.append(
                {
                    "index": index,
                    "path": str(output_path),
                    "sha256": sha256(output_path),
                }
            )
            continue
        source_path = (
            config.campaign_root
            / "source-70b-openbookqa-dev"
            / f"sample-{index:03d}.safetensors"
        )
        dynamic, boundary, prefix = _load_sharded_source_prefix(model, source_path)
        with torch.inference_mode():
            position = boundary.new_full((1,), prefix)
            boundary_output = model.language_model(
                input_ids=boundary,
                past_key_values=dynamic,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                return_dict=True,
            )
            dynamic = boundary_output.past_key_values
            next_logits = boundary_output.logits[:, -1, :]
            logits = []
            tokens = []
            for step in range(config.rollout_steps):
                logits.append(next_logits.detach().to("cpu", dtype=torch.bfloat16))
                next_token = next_logits.argmax(dim=-1, keepdim=True)
                tokens.append(next_token.detach().cpu())
                if step + 1 == config.rollout_steps:
                    break
                position = next_token.new_full((1,), prefix + step + 1)
                next_output = model.language_model(
                    input_ids=next_token,
                    past_key_values=dynamic,
                    cache_position=position,
                    position_ids=position.unsqueeze(0),
                    use_cache=True,
                    return_dict=True,
                )
                dynamic = next_output.past_key_values
                next_logits = next_output.logits[:, -1, :]
        temporary = output_path.with_suffix(".safetensors.tmp")
        save_file(
            {
                "teacher_logits": torch.stack(logits, dim=1).contiguous(),
                "teacher_token_ids": torch.cat(tokens, dim=1).contiguous(),
            },
            temporary,
            metadata={
                "sample_index": str(index),
                "source_pin": SOURCE_PIN,
                "rollout_steps": str(config.rollout_steps),
                "prefix_positions": str(prefix),
                "boundary_token_id": str(int(boundary.item())),
            },
        )
        os.replace(temporary, output_path)
        rows_written.append(
            {"index": index, "path": str(output_path), "sha256": sha256(output_path)}
        )
        del boundary_output, dynamic, boundary, logits, tokens
        torch.cuda.empty_cache()
        if index % 8 == 0 or index + 1 == FORBIDDEN_FINAL_START:
            progress(
                5 + int(94 * (index + 1) / FORBIDDEN_FINAL_START),
                f"captured teacher {index + 1}/{FORBIDDEN_FINAL_START}",
            )
    atomic_json(
        config.teacher_dir / "manifest.json",
        {
            "schema_version": "ultravox-frozen-teacher-trajectories/v1",
            "source_pin": SOURCE_PIN,
            "rollout_steps": config.rollout_steps,
            "indices": [0, FORBIDDEN_FINAL_START - 1],
            "forbidden_final_indices": [384, 454],
            "rows": rows_written,
        },
    )


def _prepare_cache_sample(
    config: ExperimentConfig,
    artifact: Any,
    target_adapter: QwenRotaryAdapter,
    index: int,
) -> tuple[
    tuple[CacheLayer, ...],
    tuple[CacheLayer, ...],
    tuple[CacheLayer, ...],
    Any,
]:
    import torch

    if index >= FORBIDDEN_FINAL_START:
        raise ValueError("final indices 384-454 must never be opened")
    source_root = config.source_cache_dir or (
        config.campaign_root / "source-70b-openbookqa-dev"
    )
    source, source_boundary = _load_content_cache(
        source_root / f"sample-{index:03d}.safetensors",
        SOURCE_LAYERS,
        config.device,
    )
    target_content, target_boundary = _load_content_cache(
        config.campaign_root
        / "target-8b-openbookqa-dev"
        / f"sample-{index:03d}.safetensors",
        TARGET_LAYERS,
        config.device,
    )
    if int(source_boundary.item()) != int(target_boundary.item()):
        raise ValueError(f"boundary token mismatch for sample {index}")
    if source[0].keys.shape[2] != target_content[0].keys.shape[2]:
        raise ValueError(f"prefix length mismatch for sample {index}")
    positions = torch.arange(source[0].keys.shape[2], device=config.device)
    ridge = map_source_cache_to_target_cache(
        source, artifact, positions=positions, target_rope=target_adapter
    )
    native = _target_post_rope_cache(target_content, target_adapter, positions)
    return source, ridge, native, target_boundary


def _prepare_sample(
    config: ExperimentConfig,
    artifact: Any,
    target_adapter: QwenRotaryAdapter,
    index: int,
) -> tuple[
    tuple[CacheLayer, ...],
    tuple[CacheLayer, ...],
    tuple[CacheLayer, ...],
    Any,
    Any,
    Any,
]:
    source, ridge, native, target_boundary = _prepare_cache_sample(
        config, artifact, target_adapter, index
    )
    teacher_logits, teacher_tokens = _load_teacher(config, index, config.device)
    return source, ridge, native, target_boundary, teacher_logits, teacher_tokens


def cache_reconstruction_loss(
    candidate: Sequence[CacheLayer], native: Sequence[CacheLayer]
) -> tuple[Any, dict[str, float]]:
    """Scale-invariant target-cache loss used when a 70B teacher cannot be resident."""

    import torch

    key_terms = []
    value_terms = []
    for candidate_layer, native_layer in zip(candidate, native, strict=True):
        native_key = native_layer.keys.float()
        native_value = native_layer.values.float()
        key_terms.append(
            torch.nn.functional.mse_loss(candidate_layer.keys.float(), native_key)
            / native_key.square().mean().clamp_min(1e-8)
        )
        value_terms.append(
            torch.nn.functional.mse_loss(candidate_layer.values.float(), native_value)
            / native_value.square().mean().clamp_min(1e-8)
        )
    key_loss = torch.stack(key_terms).mean()
    value_loss = torch.stack(value_terms).mean()
    loss = 0.5 * (key_loss + value_loss)
    return loss, {
        "loss": float(loss.detach().cpu()),
        "normalized_key_mse": float(key_loss.detach().cpu()),
        "normalized_value_mse": float(value_loss.detach().cpu()),
    }


def _candidate_cache(
    source: Sequence[CacheLayer],
    ridge: Sequence[CacheLayer],
    residual: SameLayerLowRankKVResidual,
    artifact: Any,
    adapter: QwenRotaryAdapter,
) -> tuple[CacheLayer, ...]:
    import torch

    positions = torch.arange(ridge[0].keys.shape[2], device=ridge[0].keys.device)
    return _apply_residual_to_base(
        ridge,
        residual,
        positions=positions,
        base_mode="ridge",
        source_rope=None,
        target_rope=adapter,
        source_cache=source,
        target_cache=None,
        feature_mode=FEATURE_MODE,
        artifact=artifact,
    )


def _task_checkpoint_diagnostics(
    *,
    config: ExperimentConfig,
    artifact: Any,
    adapter: QwenRotaryAdapter,
    residual: SameLayerLowRankKVResidual,
    target_model: Any,
    tokenizer: Any,
    references: Sequence[str],
    step: int,
) -> dict[str, object]:
    """Run the frozen 64-row gate without addressing any prospective row."""

    import torch

    correct = invalid = ridge_invalid = 0
    ridge_kl_total = residual_kl_total = 0.0
    with torch.no_grad():
        for index in VALIDATION_INDICES:
            source, ridge, native, boundary = _prepare_cache_sample(
                config, artifact, adapter, index
            )
            candidate = _candidate_cache(source, ridge, residual, artifact, adapter)
            teacher_logits, teacher_tokens = _load_teacher(config, index, config.device)
            residual_logits = _forced_logits(
                target_model, candidate, boundary, teacher_tokens, requires_grad=False
            )
            ridge_logits = _forced_logits(
                target_model, ridge, boundary, teacher_tokens, requires_grad=False
            )
            native_logits = _forced_logits(
                target_model, native, boundary, teacher_tokens, requires_grad=False
            )
            _, residual_terms = source_teacher_objective_loss(
                candidate_logits=residual_logits.float(),
                source_teacher_logits=teacher_logits.float(),
                native_8b_logits=native_logits.float(),
                native_8b_anchor_weight=0.0,
            )
            _, ridge_terms = source_teacher_objective_loss(
                candidate_logits=ridge_logits.float(),
                source_teacher_logits=teacher_logits.float(),
                native_8b_logits=native_logits.float(),
                native_8b_anchor_weight=0.0,
            )
            residual_kl_total += residual_terms["source_teacher_kl"]
            ridge_kl_total += ridge_terms["source_teacher_kl"]
            residual_text = tokenizer.decode(
                _greedy_tokens(
                    target_model,
                    candidate,
                    boundary,
                    max_new_tokens=16,
                    eos_token_id=tokenizer.eos_token_id,
                ),
                skip_special_tokens=True,
            ).strip()
            ridge_text = tokenizer.decode(
                _greedy_tokens(
                    target_model,
                    ridge,
                    boundary,
                    max_new_tokens=16,
                    eos_token_id=tokenizer.eos_token_id,
                ),
                skip_special_tokens=True,
            ).strip()
            prediction = _extract_choice(residual_text)
            correct += int(prediction == references[index])
            invalid += int(prediction is None)
            ridge_invalid += int(_extract_choice(ridge_text) is None)
    count = len(VALIDATION_INDICES)
    ridge_kl = ridge_kl_total / count
    residual_kl = residual_kl_total / count
    reason = checkpoint_stop_reason(
        step=step,
        correct=correct,
        invalid_outputs=invalid,
        baseline_invalid_outputs=ridge_invalid,
        ridge_teacher_kl=ridge_kl,
        residual_teacher_kl=residual_kl,
    )
    return {
        "step": step,
        "correct": correct,
        "count": count,
        "invalid_outputs": invalid,
        "baseline_invalid_outputs": ridge_invalid,
        "ridge_source_teacher_kl": ridge_kl,
        "residual_source_teacher_kl": residual_kl,
        "teacher_kl_improvement_fraction": (ridge_kl - residual_kl)
        / max(ridge_kl, 1e-12),
        "stop_reason": reason,
    }


def train_and_evaluate(
    config: ExperimentConfig, *, objective: str = "teacher_kl"
) -> dict[str, object]:
    import torch
    import transformers

    config.validate()
    if objective not in {"teacher_kl", "cache_reconstruction", "task_aligned"}:
        raise ValueError(f"unsupported objective: {objective}")
    uses_teacher = objective in {"teacher_kl", "task_aligned"}
    task_aligned = objective == "task_aligned"
    if task_aligned and config.data_path is None:
        raise ValueError("task-aligned training requires --data-path")
    _install_awq_transformers_compat()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config_record = {
        **config_payload(config),
        **residual_spec(),
        "objective": objective,
    }
    atomic_json(config.output_dir / "config.json", config_record)
    teacher_manifest_path = config.teacher_dir / "manifest.json"
    if uses_teacher:
        teacher_manifest = json.loads(teacher_manifest_path.read_text())
        if teacher_manifest["indices"] != [0, 383]:
            raise ValueError("teacher manifest must contain only samples 0-383")
    progress(3, "loading frozen Ultravox 8B and ridge mapper")
    model = transformers.AutoModel.from_pretrained(
        str(config.campaign_root / "patched-8b"),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    model.requires_grad_(False)
    tokenizer = transformers.AutoProcessor.from_pretrained(
        str(config.campaign_root / "patched-8b"),
        trust_remote_code=True,
        local_files_only=True,
    ).tokenizer
    references = (
        load_development_references(config.data_path) if task_aligned else None
    )
    label_token_ids = choice_token_ids(tokenizer) if task_aligned else None
    target_model = model.language_model
    adapter = QwenRotaryAdapter(target_model)
    artifact_for_digest = load_mapper_artifact(config.mapper_path, device="cpu")
    mapper_digest = artifact_for_digest.digest()
    del artifact_for_digest
    artifact = load_mapper_artifact(
        config.mapper_path, device=config.device, dtype=torch.bfloat16
    )
    residual_input_dim = mapper_source_base_input_dim(artifact)
    mapper_k = (residual_input_dim - HEAD_DIM) // int(artifact.head_dim)
    config_record.update(
        {"mapper_k": mapper_k, "residual_input_dim": residual_input_dim}
    )
    atomic_json(config.output_dir / "config.json", config_record)
    residual = build_residual(
        torch, input_dim=residual_input_dim, scale=config.residual_scale
    ).to(
        config.device, torch.float32
    )
    optimizer = torch.optim.AdamW(
        residual.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    training_steps = (
        config.task_aligned_cycles * TASK_ALIGNED_CYCLE_STEPS
        if task_aligned
        else config.steps
    )
    training_config = {
        **residual_spec(),
        "steps": training_steps,
        "rollout_steps": config.rollout_steps,
        "lr": config.lr,
        "min_lr": config.min_lr,
        "warmup_steps": config.warmup_steps,
        "weight_decay": config.weight_decay,
        "native_8b_anchor_weight": config.native_anchor_weight,
        "residual_scale": config.residual_scale,
        "mapper_k": mapper_k,
        "residual_input_dim": residual_input_dim,
        "seed": config.seed,
        "objective": objective,
        "task_aligned_cycles": config.task_aligned_cycles,
        "teacher_aux_weight": config.teacher_aux_weight,
        "checkpoint_policy": (
            "every_80_steps: stop <=54/64, added invalid outputs, nonfinite, or "
            "<57/64 with <5% teacher-KL improvement"
            if task_aligned
            else None
        ),
    }
    sample_manifest = {
        "train": list(TRAIN_INDICES),
        "validation": list(VALIDATION_INDICES),
        "forbidden_final": [384, 454],
        "mapper_sha256": sha256(config.mapper_path),
        "mapper_digest": mapper_digest,
        "objective": objective,
    }
    if uses_teacher:
        sample_manifest["teacher_manifest_sha256"] = sha256(teacher_manifest_path)
    atomic_json(
        config.output_dir / "sample_manifest.json",
        sample_manifest,
    )
    # Exact-zero identity is checked on an actual training cache before any update.
    cache_sample = _prepare_cache_sample(config, artifact, adapter, TRAIN_INDICES[0])
    source, ridge, native, boundary = cache_sample
    candidate = _candidate_cache(source, ridge, residual, artifact, adapter)
    for base_layer, candidate_layer in zip(ridge, candidate, strict=True):
        if not torch.equal(base_layer.keys, candidate_layer.keys) or not torch.equal(
            base_layer.values, candidate_layer.values
        ):
            raise AssertionError("exact-zero gated residual does not reproduce ridge")
    del source, ridge, native, boundary, candidate, cache_sample
    torch.cuda.empty_cache()

    order = list(TRAIN_INDICES)
    random.Random(config.seed).shuffle(order)
    metrics_path = config.output_dir / "training.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    for step in range(1, training_steps + 1):
        cycle = (step - 1) // len(order)
        if task_aligned and (step - 1) % len(order) == 0:
            order = list(TRAIN_INDICES)
            random.Random(config.seed + cycle).shuffle(order)
        index = order[(step - 1) % len(order)]
        source, ridge, native, boundary = _prepare_cache_sample(
            config, artifact, adapter, index
        )
        candidate = _candidate_cache(source, ridge, residual, artifact, adapter)
        optimizer.zero_grad(set_to_none=True)
        if uses_teacher:
            teacher_logits, teacher_tokens = _load_teacher(config, index, config.device)
            candidate_logits = _forced_logits(
                target_model,
                candidate,
                boundary,
                teacher_tokens,
                requires_grad=True,
            )
            native_logits = _forced_logits(
                target_model,
                native,
                boundary,
                teacher_tokens,
                requires_grad=False,
            )
            if task_aligned:
                assert references is not None and label_token_ids is not None
                loss, terms = task_aligned_objective_loss(
                    candidate_logits=candidate_logits,
                    correct_token_id=label_token_ids[CHOICES.index(references[index])],
                    teacher_logits=teacher_logits,
                    native_logits=native_logits,
                    teacher_aux_weight=config.teacher_aux_weight,
                    native_anchor_weight=config.native_anchor_weight,
                )
            else:
                loss, terms = source_teacher_objective_loss(
                    candidate_logits=candidate_logits.float(),
                    source_teacher_logits=teacher_logits.float(),
                    native_8b_logits=native_logits.float(),
                    native_8b_anchor_weight=config.native_anchor_weight,
                )
        else:
            loss, terms = cache_reconstruction_loss(candidate, native)
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"nonfinite task loss at step {step}")
        loss.backward()
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.0).item()
        )
        if not math.isfinite(gradient_norm):
            raise FloatingPointError(f"nonfinite gradient norm at step {step}")
        learning_rate = _lr(step, config, total_steps=training_steps)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.step()
        row = {
            "step": step,
            "sample_index": index,
            "lr": learning_rate,
            "gradient_norm": gradient_norm,
            **terms,
        }
        append_jsonl(metrics_path, row)
        del source, ridge, native, candidate, loss
        if uses_teacher:
            del candidate_logits, native_logits, teacher_logits, teacher_tokens
        torch.cuda.empty_cache()
        if task_aligned and step % TASK_ALIGNED_CHECKPOINT_STEPS == 0:
            assert references is not None
            save_checkpoint(
                config.output_dir / f"checkpoint-{step:04d}.pt",
                torch=torch,
                residual=residual,
                optimizer=optimizer,
                step=step,
                base_mode="ridge",
                feature_mode=FEATURE_MODE,
                mapper_path=str(config.mapper_path),
                mapper_digest=mapper_digest,
                source_device="frozen_teacher_artifacts",
                target_device=config.device,
                training_config=training_config,
                objective=objective,
                source_teacher_pin=SOURCE_PIN,
                target_decoder_pin=TARGET_PIN,
                native_8b_anchor_weight=config.native_anchor_weight,
            )
            diagnostic = _task_checkpoint_diagnostics(
                config=config,
                artifact=artifact,
                adapter=adapter,
                residual=residual,
                target_model=target_model,
                tokenizer=tokenizer,
                references=references,
                step=step,
            )
            atomic_json(
                config.output_dir / f"checkpoint-{step:04d}-diagnostics.json",
                diagnostic,
            )
            if diagnostic["stop_reason"] is not None:
                atomic_json(
                    config.output_dir / "early-stop.json",
                    {"status": "stopped", **diagnostic},
                )
                raise RuntimeError(f"task-aligned early stop: {diagnostic['stop_reason']}")
        if step % 5 == 0 or step == training_steps:
            progress(
                training_progress_percent(step, training_steps),
                f"trained residual step {step}/{training_steps}",
                loss=row["loss"],
            )

    checkpoint = config.output_dir / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=training_steps,
        base_mode="ridge",
        feature_mode=FEATURE_MODE,
        mapper_path=str(config.mapper_path),
        mapper_digest=mapper_digest,
        source_device=(
            "frozen_teacher_artifacts" if uses_teacher else "existing_content_caches"
        ),
        target_device=config.device,
        training_config=training_config,
        objective=objective,
        source_teacher_pin=SOURCE_PIN,
        target_decoder_pin=TARGET_PIN,
        native_8b_anchor_weight=config.native_anchor_weight,
    )

    references = _load_validation_references(config.campaign_root)
    validation_rows = []
    progress(62, "evaluating frozen validation indices 320-383")
    for ordinal, index in enumerate(VALIDATION_INDICES):
        source, ridge, native, boundary = _prepare_cache_sample(
            config, artifact, adapter, index
        )
        candidate = _candidate_cache(source, ridge, residual, artifact, adapter)
        if uses_teacher:
            teacher_logits, teacher_tokens = _load_teacher(config, index, config.device)
            with torch.no_grad():
                residual_logits = _forced_logits(
                    target_model,
                    candidate,
                    boundary,
                    teacher_tokens,
                    requires_grad=False,
                )
                ridge_logits = _forced_logits(
                    target_model,
                    ridge,
                    boundary,
                    teacher_tokens,
                    requires_grad=False,
                )
                native_logits = _forced_logits(
                    target_model,
                    native,
                    boundary,
                    teacher_tokens,
                    requires_grad=False,
                )
                _, residual_terms = source_teacher_objective_loss(
                    candidate_logits=residual_logits.float(),
                    source_teacher_logits=teacher_logits.float(),
                    native_8b_logits=native_logits.float(),
                    native_8b_anchor_weight=config.native_anchor_weight,
                )
                ridge_teacher_kl, _ = source_teacher_objective_loss(
                    candidate_logits=ridge_logits.float(),
                    source_teacher_logits=teacher_logits.float(),
                    native_8b_logits=native_logits.float(),
                    native_8b_anchor_weight=0.0,
                )
            objective_metrics = {
                "residual_source_teacher_kl": residual_terms["source_teacher_kl"],
                "residual_native_8b_anchor_kl": residual_terms["native_8b_anchor_kl"],
                "ridge_source_teacher_kl": float(ridge_teacher_kl.cpu()),
            }
        else:
            with torch.no_grad():
                _, residual_reconstruction = cache_reconstruction_loss(
                    candidate, native
                )
                _, ridge_reconstruction = cache_reconstruction_loss(ridge, native)
            objective_metrics = {
                "residual_normalized_key_mse": residual_reconstruction[
                    "normalized_key_mse"
                ],
                "residual_normalized_value_mse": residual_reconstruction[
                    "normalized_value_mse"
                ],
                "ridge_normalized_key_mse": ridge_reconstruction["normalized_key_mse"],
                "ridge_normalized_value_mse": ridge_reconstruction[
                    "normalized_value_mse"
                ],
            }
        ridge_tokens = _greedy_tokens(
            target_model,
            ridge,
            boundary,
            max_new_tokens=16,
            eos_token_id=tokenizer.eos_token_id,
        )
        residual_tokens = _greedy_tokens(
            target_model,
            candidate,
            boundary,
            max_new_tokens=16,
            eos_token_id=tokenizer.eos_token_id,
        )
        ridge_output = tokenizer.decode(ridge_tokens, skip_special_tokens=True).strip()
        residual_output = tokenizer.decode(
            residual_tokens, skip_special_tokens=True
        ).strip()
        reference = str(references[index]["reference"])
        validation_rows.append(
            {
                "index": index,
                "reference": reference,
                "native_8b_predicted": references[index]["native_8b_predicted"],
                "native_8b_correct": bool(references[index]["native_8b_correct"]),
                "ridge_output": ridge_output,
                "ridge_predicted": _extract_choice(ridge_output),
                "ridge_correct": _extract_choice(ridge_output) == reference,
                "residual_output": residual_output,
                "residual_predicted": _extract_choice(residual_output),
                "residual_correct": _extract_choice(residual_output) == reference,
                **objective_metrics,
            }
        )
        del source, ridge, native, candidate
        if uses_teacher:
            del teacher_logits, teacher_tokens
        torch.cuda.empty_cache()
        if ordinal % 4 == 0 or ordinal + 1 == len(VALIDATION_INDICES):
            progress(
                62 + int(36 * (ordinal + 1) / len(VALIDATION_INDICES)),
                f"validated {ordinal + 1}/64",
            )

    count = len(validation_rows)
    result: dict[str, object] = {
        "schema_version": "ultravox-gated-residual-validation/v1",
        "status": "complete",
        "split": {
            "train": [0, 319],
            "validation": [320, 383],
            "final_384_454_opened": False,
        },
        "configuration": training_config,
        "source_pin": SOURCE_PIN,
        "target_pin": TARGET_PIN,
        "mapper_path": str(config.mapper_path),
        "mapper_digest": mapper_digest,
        "mapper_sha256": sha256(config.mapper_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "count": count,
        "native_8b_correct": sum(row["native_8b_correct"] for row in validation_rows),
        "native_8b_accuracy": sum(row["native_8b_correct"] for row in validation_rows)
        / count,
        "ridge_correct": sum(row["ridge_correct"] for row in validation_rows),
        "ridge_accuracy": sum(row["ridge_correct"] for row in validation_rows) / count,
        "residual_correct": sum(row["residual_correct"] for row in validation_rows),
        "residual_accuracy": sum(row["residual_correct"] for row in validation_rows)
        / count,
        "rows": validation_rows,
    }
    if uses_teacher:
        result.update(
            {
                "mean_ridge_source_teacher_kl": sum(
                    row["ridge_source_teacher_kl"] for row in validation_rows
                )
                / count,
                "mean_residual_source_teacher_kl": sum(
                    row["residual_source_teacher_kl"] for row in validation_rows
                )
                / count,
                "mean_residual_native_8b_anchor_kl": sum(
                    row["residual_native_8b_anchor_kl"] for row in validation_rows
                )
                / count,
            }
        )
    else:
        for prefix in ("ridge", "residual"):
            for kind in ("key", "value"):
                field = f"{prefix}_normalized_{kind}_mse"
                result[f"mean_{field}"] = (
                    sum(row[field] for row in validation_rows) / count
                )
    atomic_json(config.output_dir / "validation.json", result)
    progress(
        100,
        "bounded Ultravox residual experiment complete",
        residual_accuracy=result["residual_accuracy"],
    )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = Path.home() / "ultravox_campaign"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "capture-teacher",
            "train-eval",
            "train-reconstruction-eval",
            "train-task-aligned-eval",
        ),
    )
    parser.add_argument("--campaign-root", type=Path, default=root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "gated-residual-k4-v64-train0-319-val320-383",
    )
    parser.add_argument(
        "--mapper",
        type=Path,
        default=root
        / "ridge-arms/normalized-k2-ridge-10-train0-319-eval320-383.safetensors",
    )
    parser.add_argument(
        "--teacher-dir", type=Path, default=root / "teacher-trajectories-0-383"
    )
    parser.add_argument(
        "--source-cache-dir",
        type=Path,
        default=None,
        help=(
            "Content-space source caches used for mapper/residual training. "
            "Defaults to <campaign-root>/source-70b-openbookqa-dev; pass the "
            "NF4 capture directory when training an NF4-aware mapper."
        ),
    )
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--native-anchor-weight", type=float, default=0.05)
    parser.add_argument("--residual-scale", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Pinned OpenBookQA parquet. Required only by train-task-aligned-eval.",
    )
    parser.add_argument("--task-aligned-cycles", type=int, default=1)
    parser.add_argument("--teacher-aux-weight", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = ExperimentConfig(
        campaign_root=args.campaign_root,
        output_dir=args.output_dir,
        mapper_path=args.mapper,
        teacher_dir=args.teacher_dir,
        source_cache_dir=args.source_cache_dir,
        steps=args.steps,
        rollout_steps=args.rollout_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        native_anchor_weight=args.native_anchor_weight,
        residual_scale=args.residual_scale,
        seed=args.seed,
        device=args.device,
        data_path=args.data_path,
        task_aligned_cycles=args.task_aligned_cycles,
        teacher_aux_weight=args.teacher_aux_weight,
    )
    config.validate()
    if args.phase == "capture-teacher":
        capture_teacher(config)
    elif args.phase == "train-reconstruction-eval":
        train_and_evaluate(config, objective="cache_reconstruction")
    elif args.phase == "train-task-aligned-eval":
        train_and_evaluate(config, objective="task_aligned")
    else:
        train_and_evaluate(config)


if __name__ == "__main__":
    main()
