"""Train a leakage-safe nonlinear residual for Ultravox 8B -> 1B cache transfer.

The ridge mapper is frozen. Only an exactly zero-initialized MLP residual is
optimized, using OpenBookQA labels and the frozen Ultravox 1B language decoder.
The train and validation index sets are constants by design. This program has no
code path that reads the final-test indices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from router.research.real_kv_transfer.ultravox_pairs import (
    PAIR_V05,
    default_capture_root,
    default_model_path,
    select_pair,
    validate_cache_tensor_geometry,
    validate_capture_metadata,
    validate_local_model_pin,
    validate_runtime_geometry,
)

TRAIN_INDICES = tuple(range(0, 320))
VALIDATION_INDICES = tuple(range(320, 384))
FIRST_FORBIDDEN_INDEX = 384
CHOICES = ("A", "B", "C", "D")
OBJECTIVES = ("choice_ce", "full_vocab_ce", "choice_nonchoice_margin")
# Historical aliases remain public for existing analysis/tests. New runs resolve
# these values from ``TrainingConfig.pair_key``.
SOURCE_ID = PAIR_V05.source.model_id
SOURCE_REVISION = PAIR_V05.source.revision
TARGET_ID = PAIR_V05.target.model_id
TARGET_REVISION = PAIR_V05.target.revision
MAPPER_SPLIT_MARKER = "train0-319-eval320-383"


@dataclass(frozen=True)
class TrainingConfig:
    model_path: Path
    source_root: Path
    data_path: Path
    mapper_path: Path
    output_dir: Path
    device: str
    epochs: int
    rank: int
    learning_rate: float
    weight_decay: float
    gradient_accumulation: int
    max_grad_norm: float
    patience: int
    max_new_tokens: int
    seed: int
    objective: str = "choice_ce"
    nonchoice_margin: float = 0.0
    stability_anchor_weight: float = 0.0
    max_invalid_rate: float = 1.0
    min_promotion_accuracy_gain: float = 0.0
    pair_key: str = "v05"

    def validate(self) -> None:
        select_pair(self.pair_key)
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight decay must be non-negative")
        if self.gradient_accumulation <= 0:
            raise ValueError("gradient accumulation must be positive")
        if self.max_grad_norm <= 0:
            raise ValueError("max grad norm must be positive")
        if self.patience <= 0:
            raise ValueError("patience must be positive")
        if self.max_new_tokens <= 0:
            raise ValueError("max new tokens must be positive")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if self.nonchoice_margin < 0:
            raise ValueError("nonchoice margin must be non-negative")
        if self.stability_anchor_weight < 0:
            raise ValueError("stability anchor weight must be non-negative")
        if not 0 <= self.max_invalid_rate <= 1:
            raise ValueError("max invalid rate must be between zero and one")
        if self.min_promotion_accuracy_gain < 0:
            raise ValueError("minimum promotion accuracy gain must be non-negative")
        validate_indices(TRAIN_INDICES, split="train")
        validate_indices(VALIDATION_INDICES, split="validation")
        if set(TRAIN_INDICES) & set(VALIDATION_INDICES):
            raise ValueError("train and validation indices overlap")
        verify_mapper_split_name(self.mapper_path)


def validate_indices(indices: Sequence[int], *, split: str) -> None:
    """Reject any accidental access outside the immutable development partition."""

    if not indices:
        raise ValueError(f"{split} indices must not be empty")
    if any(index < 0 for index in indices):
        raise ValueError(f"{split} indices must be non-negative")
    forbidden = [index for index in indices if index >= FIRST_FORBIDDEN_INDEX]
    if forbidden:
        raise ValueError(
            f"{split} includes forbidden final-test indices; first invalid index is {min(forbidden)}"
        )


def verify_mapper_split_name(path: Path) -> None:
    """Require the selected mapper's immutable train/validation split marker.

    Legacy mapper artifacts do not encode fit indices in safetensors metadata, so
    the campaign's canonical filename is the only available split provenance.
    The loaded artifact digest is recorded separately in every output.
    """

    if MAPPER_SPLIT_MARKER not in path.stem:
        raise ValueError(
            f"mapper filename must contain {MAPPER_SPLIT_MARKER!r}; refusing an "
            "artifact whose fit/selection split cannot be verified"
        )


def bounded_references(batches: Iterable[Sequence[Any]]) -> tuple[str, ...]:
    """Consume exactly rows 0..383 from already bounded, ordered batches."""

    references: list[str] = []
    for batch in batches:
        remaining = FIRST_FORBIDDEN_INDEX - len(references)
        if remaining <= 0:
            break
        # The caller requests batch_size=64, which divides 384 exactly. Refuse a
        # crossing batch rather than slicing data that could include final-test rows.
        if len(batch) > remaining:
            raise ValueError("reference batch crosses the forbidden index boundary")
        for value in batch:
            reference = str(value).strip().upper()
            if reference not in CHOICES:
                raise ValueError(f"invalid OpenBookQA reference {reference!r}")
            references.append(reference)
        if len(references) == FIRST_FORBIDDEN_INDEX:
            break
    if len(references) != FIRST_FORBIDDEN_INDEX:
        raise ValueError(
            f"expected exactly {FIRST_FORBIDDEN_INDEX} development references, got {len(references)}"
        )
    return tuple(references)


def load_development_references(path: Path) -> tuple[str, ...]:
    """Read labels through index 383 and stop before the final-test partition."""

    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)

    def batches() -> Iterable[Sequence[Any]]:
        for batch in parquet.iter_batches(batch_size=64, columns=["reference"]):
            yield batch.column("reference").to_pylist()

    return bounded_references(batches())


def choice_token_ids(tokenizer: Any) -> tuple[int, ...]:
    ids: list[int] = []
    for choice in CHOICES:
        encoded = [
            int(token) for token in tokenizer.encode(choice, add_special_tokens=False)
        ]
        if len(encoded) != 1:
            raise ValueError(f"choice {choice!r} is not exactly one tokenizer token")
        ids.append(encoded[0])
    if len(set(ids)) != len(ids):
        raise ValueError("choice token IDs are not unique")
    return tuple(ids)


def objective_loss(
    logits: Any,
    *,
    correct_token_id: int,
    choice_ids: Sequence[int],
    objective: str,
    nonchoice_margin: float = 0.0,
):
    """Score the first token, preserving the historical four-choice default."""

    import torch

    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}")
    correct_choice_index = list(choice_ids).index(correct_token_id)
    target = torch.tensor([correct_choice_index], device=logits.device)
    choice_ce = torch.nn.functional.cross_entropy(logits[:, list(choice_ids)].float(), target)
    if objective == "choice_ce":
        return choice_ce
    if objective == "full_vocab_ce":
        token_target = torch.tensor([correct_token_id], device=logits.device)
        return torch.nn.functional.cross_entropy(logits.float(), token_target)

    # Keep the existing A/B/C/D ranking term and additionally force the correct
    # label above the aggregate mass of every token outside the choice set.
    mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
    mask[list(choice_ids)] = False
    nonchoice_lse = torch.logsumexp(logits[:, mask].float(), dim=-1)
    correct = logits[:, correct_token_id].float()
    margin_loss = torch.relu(nonchoice_lse + nonchoice_margin - correct).mean()
    return choice_ce + margin_loss


def stability_anchor(candidate: Any, base: Any):
    """Mean squared cache drift from the frozen ridge/native baseline."""

    terms = []
    for after, before in zip(candidate, base, strict=True):
        terms.extend(((after.keys - before.keys).float().square().mean(),
                      (after.values - before.values).float().square().mean()))
    return sum(terms) / len(terms)


def extract_choice(text: str) -> str | None:
    match = re.search(r"(?:^|\b)([ABCD])(?:\b|[.)])", text.strip().upper())
    return match.group(1) if match else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def progress(percent: int, message: str) -> None:
    print(
        "JCODE_PROGRESS " + json.dumps({"percent": percent, "message": message}),
        flush=True,
    )


def install_transformers_activation_compatibility(activations: Any | None = None) -> None:
    """Restore the activation alias required by pinned AutoAWQ through PEFT.

    The Ultravox remote module imports PEFT while Transformers checks its imports.
    In the campaign environment, PEFT then imports AutoAWQ 0.2.9, whose import
    still references the pre-4.57 ``PytorchGELUTanh`` name.  The implementation
    is identical to Transformers' current ``GELUTanh`` class.
    """

    if activations is None:
        import transformers.activations as activations

    if not hasattr(activations, "PytorchGELUTanh"):
        activations.PytorchGELUTanh = activations.GELUTanh


def load_content_cache(path: Path, layer_count: int, device: str, *, pair=PAIR_V05):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, framework="pt", device="cpu") as handle:
        validate_capture_metadata(handle.metadata() or {}, pair, "source")
    tensors = load_file(path)
    if pair.key != "v05" and "prefix_token_ids" not in tensors:
        raise ValueError(f"{path}: v0.3 source capture lacks exact prefix_token_ids")
    keys = torch.stack(
        [tensors[f"layers.{layer}.key_content"] for layer in range(layer_count)]
    ).to(device)
    values = torch.stack(
        [tensors[f"layers.{layer}.value"] for layer in range(layer_count)]
    ).to(device)
    boundary = tensors["boundary_token_id"].to(device)
    if boundary.shape != (1, 1):
        raise ValueError(f"{path}: boundary token must have shape [1, 1]")
    if keys.shape != values.shape or keys.ndim != 5:
        raise ValueError(f"{path}: malformed source cache geometry")
    validate_cache_tensor_geometry(keys, values, pair.source)
    return keys, values, boundary


def source_cache_path(root: Path, index: int) -> Path:
    validate_indices((index,), split="cache read")
    return root / f"sample-{index:03d}.safetensors"


def mapper_geometry(artifact: Any, pair=PAIR_V05) -> tuple[int, int, int, int]:
    if (
        artifact.source_model_id != pair.source.model_id
        or artifact.source_revision != pair.source.revision
    ):
        raise ValueError("mapper source pin is not the registered Ultravox 8B source")
    if (
        artifact.target_model_id != pair.target.model_id
        or artifact.target_revision != pair.target.revision
    ):
        raise ValueError("mapper target pin is not the registered Ultravox 1B target")
    if pair.key != "v05":
        required_metadata = {
            "ultravox_pair": pair.key,
            "greedy_alignment": "exact-prefix-token-ids",
        }
        for key, value in required_metadata.items():
            if artifact.metadata.get(key) != value:
                raise ValueError(f"mapper metadata {key!r} is not pinned to {value!r}")
    ordered = sorted(artifact.layer_maps, key=lambda layer: layer.target_layer)
    if not ordered:
        raise ValueError("mapper contains no target layers")
    if [layer.target_layer for layer in ordered] != list(range(len(ordered))):
        raise ValueError("mapper target layers are not contiguous from zero")
    heads = ordered[0].kv_heads
    head_dim = int(ordered[0].key_maps[0].weights.shape[-1])
    if any(layer.kv_heads != heads for layer in ordered):
        raise ValueError("mapper target layers have inconsistent KV head counts")
    source_layers = 1 + max(
        source_layer for layer in ordered for source_layer in layer.source_layers
    )
    if (
        artifact.source_kv_heads != pair.source.geometry.kv_heads
        or artifact.head_dim != pair.source.geometry.head_dim
    ):
        raise ValueError("mapper source geometry does not match the registered source")
    expected = pair.target.geometry
    if (len(ordered), heads, head_dim, source_layers) != (
        expected.layers,
        expected.kv_heads,
        expected.head_dim,
        pair.source.geometry.layers,
    ):
        raise ValueError("mapper geometry does not match the registered Ultravox pair")
    return len(ordered), heads, head_dim, source_layers


def map_base_cache(
    *,
    index: int,
    source_root: Path,
    source_layer_count: int,
    artifact: Any,
    target_rope: Any,
    device: str,
    pair=PAIR_V05,
):
    import torch

    from router.research.real_kv_transfer.mapper import (
        CacheLayer,
        map_source_cache_to_target_cache,
    )

    keys, values, boundary = load_content_cache(
        source_cache_path(source_root, index), source_layer_count, device, pair=pair
    )
    positions = torch.arange(keys.shape[-2], device=device, dtype=torch.long)
    source = tuple(
        CacheLayer(keys=keys[layer], values=values[layer])
        for layer in range(source_layer_count)
    )
    with torch.no_grad():
        mapped = map_source_cache_to_target_cache(
            source,
            artifact,
            positions=positions,
            source_rope=None,
            target_rope=target_rope,
        )
    # Mapper parameters are frozen and source captures are data, not graph leaves.
    mapped = tuple(
        CacheLayer(layer.keys.detach(), layer.values.detach()) for layer in mapped
    )
    return mapped, boundary, positions


def apply_candidate(base: Any, residual: Any, positions: Any, target_rope: Any):
    from router.research.real_kv_transfer.residual_rollout import apply_residual

    # Ridge keys are target post-RoPE. Strip target RoPE for MLP features, rotate
    # only the learned content-space delta, then add it to the untouched base.
    return apply_residual(
        base,
        residual,
        positions=positions,
        source_rope=target_rope,
        target_rope=target_rope,
    )


def assert_exact_zero_identity(base: Any, candidate: Any) -> None:
    import torch

    if len(base) != len(candidate):
        raise AssertionError("zero-init residual changed the layer count")
    for layer_index, (before, after) in enumerate(zip(base, candidate, strict=True)):
        if not torch.equal(before.keys, after.keys):
            raise AssertionError(f"zero-init residual changed layer {layer_index} keys")
        if not torch.equal(before.values, after.values):
            raise AssertionError(
                f"zero-init residual changed layer {layer_index} values"
            )


def decoder_step(model: Any, boundary: Any, layers: Any, positions: Any):
    from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache

    cache = create_dynamic_cache(tuple((layer.keys, layer.values) for layer in layers))
    position = positions[-1:].add(1)
    output = model.language_model(
        input_ids=boundary,
        past_key_values=cache,
        cache_position=position,
        position_ids=position.unsqueeze(0),
        use_cache=True,
        return_dict=True,
    )
    return output.logits[:, -1, :], output.past_key_values


def greedy_answer(
    model: Any,
    tokenizer: Any,
    boundary: Any,
    layers: Any,
    positions: Any,
    *,
    max_new_tokens: int,
) -> tuple[str | None, str, list[int]]:
    logits, cache = decoder_step(model, boundary, layers, positions)
    token = logits.argmax(dim=-1, keepdim=True)
    generated: list[int] = []
    prefix_length = int(positions.numel())
    for offset in range(max_new_tokens):
        token_id = int(token.item())
        generated.append(token_id)
        if token_id == tokenizer.eos_token_id or offset + 1 == max_new_tokens:
            break
        position = token.new_full((1,), prefix_length + offset + 1)
        output = model.language_model(
            input_ids=token,
            past_key_values=cache,
            cache_position=position,
            position_ids=position.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )
        cache = output.past_key_values
        token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return extract_choice(decoded), decoded, generated


def save_training_checkpoint(
    path: Path,
    *,
    residual: Any,
    optimizer: Any,
    step: int,
    epoch: int,
    config: TrainingConfig,
    mapper_digest: str,
    validation: dict[str, Any],
) -> None:
    import torch

    from router.research.real_kv_transfer.residual_rollout import save_checkpoint

    pair = select_pair(config.pair_key)
    training_config = {
        **asdict(config),
        "model_path": str(config.model_path),
        "source_root": str(config.source_root),
        "data_path": str(config.data_path),
        "mapper_path": str(config.mapper_path),
        "output_dir": str(config.output_dir),
        "train_indices": [TRAIN_INDICES[0], TRAIN_INDICES[-1]],
        "validation_indices": [VALIDATION_INDICES[0], VALIDATION_INDICES[-1]],
        "epoch": epoch,
        "validation": validation,
    }
    save_checkpoint(
        path,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=step,
        base_mode="ridge",
        feature_mode="base",
        mapper_path=str(config.mapper_path),
        mapper_digest=mapper_digest,
        target_device=config.device,
        training_config=training_config,
        objective=config.objective,
        source_teacher_pin=pair.source.pin,
        target_decoder_pin=pair.target.pin,
        native_8b_anchor_weight=config.stability_anchor_weight,
    )


def validate(
    *,
    model: Any,
    tokenizer: Any,
    choice_ids: Sequence[int],
    references: Sequence[str],
    artifact: Any,
    residual: Any,
    target_rope: Any,
    config: TrainingConfig,
    source_layer_count: int,
) -> dict[str, Any]:
    import torch

    validate_indices(VALIDATION_INDICES, split="validation")
    rows: list[dict[str, Any]] = []
    ce_total = 0.0
    actual_correct = 0
    constrained_correct = 0
    invalid_outputs = 0
    with torch.no_grad():
        for ordinal, index in enumerate(VALIDATION_INDICES):
            base, boundary, positions = map_base_cache(
                index=index,
                source_root=config.source_root,
                source_layer_count=source_layer_count,
                artifact=artifact,
                target_rope=target_rope,
                device=config.device,
                pair=select_pair(config.pair_key),
            )
            candidate = apply_candidate(base, residual, positions, target_rope)
            logits, scored_cache = decoder_step(model, boundary, candidate, positions)
            selected = logits[:, list(choice_ids)].float()
            target = torch.tensor(
                [CHOICES.index(references[index])], device=config.device
            )
            ce = torch.nn.functional.cross_entropy(selected, target)
            constrained = CHOICES[int(selected.argmax(dim=-1).item())]
            actual, decoded, token_ids = greedy_answer(
                model,
                tokenizer,
                boundary,
                candidate,
                positions,
                max_new_tokens=config.max_new_tokens,
            )
            is_actual_correct = actual == references[index]
            is_constrained_correct = constrained == references[index]
            ce_total += float(ce.item())
            actual_correct += int(is_actual_correct)
            constrained_correct += int(is_constrained_correct)
            invalid_outputs += int(actual is None)
            rows.append(
                {
                    "index": index,
                    "reference": references[index],
                    "predicted": actual,
                    "invalid_output": actual is None,
                    "correct": is_actual_correct,
                    "constrained_predicted": constrained,
                    "constrained_correct": is_constrained_correct,
                    "choice_cross_entropy": float(ce.item()),
                    "output": decoded,
                    "token_ids": token_ids,
                }
            )
            del base, candidate, logits, selected, scored_cache
            progress(
                70 + int(20 * (ordinal + 1) / len(VALIDATION_INDICES)),
                f"validated {ordinal + 1}/{len(VALIDATION_INDICES)} allowed validation caches",
            )
    count = len(VALIDATION_INDICES)
    return {
        "actual_greedy_accuracy": actual_correct / count,
        "constrained_choice_accuracy": constrained_correct / count,
        "choice_cross_entropy": ce_total / count,
        "invalid_output_count": invalid_outputs,
        "invalid_output_rate": invalid_outputs / count,
        "count": count,
        "indices": [VALIDATION_INDICES[0], VALIDATION_INDICES[-1]],
        "results": rows,
    }


def train(config: TrainingConfig) -> dict[str, Any]:
    import torch
    import transformers

    from router.research.real_kv_transfer.mapper import load_mapper_artifact
    from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
    from router.research.real_kv_transfer.residual_rollout import (
        SameLayerLowRankKVResidual,
    )

    # Must run before loading the trust_remote_code Ultravox model. Its import
    # chain reaches pinned AutoAWQ through PEFT even though this target is BF16.
    install_transformers_activation_compatibility()
    config.validate()
    pair = select_pair(config.pair_key)
    for path, description in (
        (config.model_path, "model"),
        (config.source_root, "source cache root"),
        (config.data_path, "dataset"),
        (config.mapper_path, "mapper"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{description} does not exist: {path}")
    config.output_dir.mkdir(parents=True, exist_ok=False)

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    progress(2, "loading bounded development labels and selected ridge mapper")
    references = load_development_references(config.data_path)
    artifact = load_mapper_artifact(config.mapper_path, device="cpu")
    layers, heads, head_dim, source_layers = mapper_geometry(artifact, pair)
    mapper_digest = artifact.digest()
    mapper_file_sha256 = sha256(config.mapper_path)

    manifest = {
        "format_version": "ultravox-8b-to-1b-residual-run-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_indices": [TRAIN_INDICES[0], TRAIN_INDICES[-1]],
        "validation_indices": [VALIDATION_INDICES[0], VALIDATION_INDICES[-1]],
        "final_test_access": "forbidden; no final-test CLI or code path exists",
        "mapper_path": str(config.mapper_path),
        "mapper_digest": mapper_digest,
        "mapper_sha256": mapper_file_sha256,
        "mapper_metadata": dict(artifact.metadata),
        "pair": pair.key,
        "source_pin": pair.source.pin,
        "target_pin": pair.target.pin,
        "objective": {
            "name": config.objective,
            "nonchoice_margin": config.nonchoice_margin,
            "stability_anchor_weight": config.stability_anchor_weight,
        },
        "selection_metric": "validation actual greedy OpenBookQA accuracy; CE tie-break",
        "promotion_bounds": {
            "max_invalid_rate": config.max_invalid_rate,
            "min_accuracy_gain_from_ridge": config.min_promotion_accuracy_gain,
            "patience_epochs": config.patience,
        },
        "architecture": {
            "kind": "mlp",
            "layers": layers,
            "heads": heads,
            "head_dim": head_dim,
            "rank": config.rank,
            "initialization": "exact-zero output projections",
        },
        "config": {
            **asdict(config),
            "model_path": str(config.model_path),
            "source_root": str(config.source_root),
            "data_path": str(config.data_path),
            "mapper_path": str(config.mapper_path),
            "output_dir": str(config.output_dir),
        },
    }
    atomic_json(config.output_dir / "run_manifest.json", manifest)

    progress(8, "loading frozen Ultravox 1B decoder")
    if pair.key != "v05":
        validate_local_model_pin(config.model_path, pair.target)
    model = transformers.AutoModel.from_pretrained(
        str(config.model_path),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": config.device},
        attn_implementation="sdpa",
    ).eval()
    model.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise AssertionError("Ultravox 1B decoder was not fully frozen")
    processor = transformers.AutoProcessor.from_pretrained(
        str(config.model_path), trust_remote_code=True, local_files_only=True
    )
    tokenizer = processor.tokenizer
    tokenizer_digest = validate_runtime_geometry(model, tokenizer, pair.target)
    from safetensors import safe_open

    with safe_open(
        source_cache_path(config.source_root, TRAIN_INDICES[0]),
        framework="pt",
        device="cpu",
    ) as handle:
        source_tokenizer_digest = validate_capture_metadata(
            handle.metadata() or {}, pair, "source"
        )
    if source_tokenizer_digest is not None and source_tokenizer_digest != tokenizer_digest:
        raise ValueError("source capture tokenizer differs from loaded target tokenizer")
    mapper_tokenizer_digest = artifact.metadata.get("tokenizer_fingerprint")
    if pair.key != "v05" and mapper_tokenizer_digest != tokenizer_digest:
        raise ValueError("ridge mapper tokenizer differs from loaded target tokenizer")
    choice_ids = choice_token_ids(tokenizer)
    target_rope = QwenRotaryAdapter(model.language_model)

    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=layers,
        heads=heads,
        head_dim=head_dim,
        rank=config.rank,
        kind="mlp",
    ).to(device=config.device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        residual.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    progress(12, "proving exact-zero identity before the first optimizer step")
    base, _boundary, positions = map_base_cache(
        index=TRAIN_INDICES[0],
        source_root=config.source_root,
        source_layer_count=source_layers,
        artifact=artifact,
        target_rope=target_rope,
        device=config.device,
        pair=pair,
    )
    candidate = apply_candidate(base, residual, positions, target_rope)
    assert_exact_zero_identity(base, candidate)
    del base, candidate
    torch.cuda.empty_cache()

    progress(15, "evaluating exact ridge-equivalent initialization")
    initial_validation = validate(
        model=model,
        tokenizer=tokenizer,
        choice_ids=choice_ids,
        references=references,
        artifact=artifact,
        residual=residual,
        target_rope=target_rope,
        config=config,
        source_layer_count=source_layers,
    )
    atomic_json(config.output_dir / "validation-epoch-000.json", initial_validation)
    append_jsonl(
        config.output_dir / "metrics.jsonl",
        {
            "epoch": 0,
            "step": 0,
            "validation": {
                k: v for k, v in initial_validation.items() if k != "results"
            },
        },
    )
    best_accuracy = float(initial_validation["actual_greedy_accuracy"])
    best_ce = float(initial_validation["choice_cross_entropy"])
    best_epoch = 0
    best_step = 0
    initial_accuracy = best_accuracy
    save_training_checkpoint(
        config.output_dir / "best.pt",
        residual=residual,
        optimizer=optimizer,
        step=0,
        epoch=0,
        config=config,
        mapper_digest=mapper_digest,
        validation={k: v for k, v in initial_validation.items() if k != "results"},
    )

    step = 0
    stale_epochs = 0
    for epoch in range(1, config.epochs + 1):
        order = list(TRAIN_INDICES)
        random.Random(config.seed + epoch).shuffle(order)
        validate_indices(order, split="shuffled train")
        optimizer.zero_grad(set_to_none=True)
        train_loss = 0.0
        train_correct = 0
        train_anchor = 0.0
        accumulated = 0
        for ordinal, index in enumerate(order):
            base, boundary, positions = map_base_cache(
                index=index,
                source_root=config.source_root,
                source_layer_count=source_layers,
                artifact=artifact,
                target_rope=target_rope,
                device=config.device,
                pair=pair,
            )
            candidate = apply_candidate(base, residual, positions, target_rope)
            logits, updated_cache = decoder_step(model, boundary, candidate, positions)
            selected = logits[:, list(choice_ids)].float()
            target = torch.tensor(
                [CHOICES.index(references[index])], device=config.device
            )
            correct_token_id = choice_ids[int(target.item())]
            task_loss = objective_loss(
                logits,
                correct_token_id=correct_token_id,
                choice_ids=choice_ids,
                objective=config.objective,
                nonchoice_margin=config.nonchoice_margin,
            )
            anchor = stability_anchor(candidate, base)
            loss = task_loss + config.stability_anchor_weight * anchor
            loss.backward()
            train_loss += float(loss.detach().item())
            train_anchor += float(anchor.detach().item())
            train_correct += int(
                int(selected.argmax(dim=-1).item()) == int(target.item())
            )
            accumulated += 1
            final_in_epoch = ordinal + 1 == len(order)
            if accumulated == config.gradient_accumulation or final_in_epoch:
                for parameter in residual.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated)
                torch.nn.utils.clip_grad_norm_(
                    residual.parameters(), config.max_grad_norm
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                accumulated = 0
            del base, candidate, logits, selected, loss, updated_cache
            progress(
                20 + int(45 * (ordinal + 1) / len(order)),
                f"epoch {epoch}/{config.epochs}: trained {ordinal + 1}/{len(order)} allowed caches",
            )

        validation = validate(
            model=model,
            tokenizer=tokenizer,
            choice_ids=choice_ids,
            references=references,
            artifact=artifact,
            residual=residual,
            target_rope=target_rope,
            config=config,
            source_layer_count=source_layers,
        )
        torch.cuda.empty_cache()
        atomic_json(
            config.output_dir / f"validation-epoch-{epoch:03d}.json", validation
        )
        epoch_metrics = {
            "epoch": epoch,
            "step": step,
            "train_choice_cross_entropy": train_loss / len(order),
            "train_objective_loss": train_loss / len(order),
            "train_stability_anchor": train_anchor / len(order),
            "train_constrained_choice_accuracy": train_correct / len(order),
            "validation": {k: v for k, v in validation.items() if k != "results"},
        }
        append_jsonl(config.output_dir / "metrics.jsonl", epoch_metrics)
        save_training_checkpoint(
            config.output_dir / "last.pt",
            residual=residual,
            optimizer=optimizer,
            step=step,
            epoch=epoch,
            config=config,
            mapper_digest=mapper_digest,
            validation=epoch_metrics["validation"],
        )

        accuracy = float(validation["actual_greedy_accuracy"])
        validation_ce = float(validation["choice_cross_entropy"])
        invalid_rate = float(validation["invalid_output_rate"])
        within_bounds = (
            invalid_rate <= config.max_invalid_rate
            and accuracy >= initial_accuracy + config.min_promotion_accuracy_gain
        )
        metric_improved = accuracy > best_accuracy or (
            accuracy == best_accuracy and validation_ce < best_ce
        )
        improved = within_bounds and metric_improved
        if improved:
            best_accuracy = accuracy
            best_ce = validation_ce
            best_epoch = epoch
            best_step = step
            stale_epochs = 0
            save_training_checkpoint(
                config.output_dir / "best.pt",
                residual=residual,
                optimizer=optimizer,
                step=step,
                epoch=epoch,
                config=config,
                mapper_digest=mapper_digest,
                validation=epoch_metrics["validation"],
            )
        else:
            stale_epochs += 1
        print(
            "JCODE_CHECKPOINT "
            + json.dumps(
                {
                    "message": f"epoch {epoch} complete",
                    "validation_actual_accuracy": accuracy,
                    "validation_choice_ce": validation_ce,
                    "validation_invalid_output_rate": invalid_rate,
                    "promotion_eligible": within_bounds,
                    "promotion_rejection_reasons": [
                        reason
                        for condition, reason in (
                            (invalid_rate > config.max_invalid_rate, "invalid_rate_bound"),
                            (
                                accuracy
                                < initial_accuracy + config.min_promotion_accuracy_gain,
                                "minimum_accuracy_gain",
                            ),
                            (not metric_improved, "no_metric_improvement"),
                        )
                        if condition
                    ],
                    "stale_epochs": stale_epochs,
                    "patience": config.patience,
                    "best_epoch": best_epoch,
                }
            ),
            flush=True,
        )
        if stale_epochs >= config.patience:
            break

    summary = {
        **manifest,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "best_validation_actual_greedy_accuracy": best_accuracy,
        "best_validation_choice_cross_entropy": best_ce,
        "epochs_completed": epoch,
        "optimizer_steps": step,
        "best_checkpoint": str(config.output_dir / "best.pt"),
        "last_checkpoint": str(config.output_dir / "last.pt") if step else None,
    }
    atomic_json(config.output_dir / "summary.json", summary)
    progress(100, "residual training and validation complete")
    return summary


def default_output_dir(pair_key: str = "v05") -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path.home() / "ultravox_campaign"
    if pair_key != "v05":
        root /= pair_key
    return root / f"8b-to-1b-residual-{timestamp}"


def parse_args(argv: Sequence[str] | None = None) -> TrainingConfig:
    campaign = Path.home() / "ultravox_campaign"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=("v05", "v03"), default="v05")
    parser.add_argument(
        "--mapper",
        type=Path,
        required=True,
        help="selected train0-319/eval320-383 ridge safetensors",
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument(
        "--source-root", type=Path, default=None
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=campaign / "data/openbookqa/test-00000-of-00001.parquet",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--objective", choices=OBJECTIVES, default="choice_ce")
    parser.add_argument("--nonchoice-margin", type=float, default=0.0)
    parser.add_argument("--stability-anchor-weight", type=float, default=0.0)
    parser.add_argument("--max-invalid-rate", type=float, default=1.0)
    parser.add_argument("--min-promotion-accuracy-gain", type=float, default=0.0)
    args = parser.parse_args(argv)
    pair = select_pair(args.pair)
    config = TrainingConfig(
        model_path=(args.model_path or default_model_path(pair, "target", campaign)).expanduser(),
        source_root=(args.source_root or default_capture_root(pair, "source", campaign)).expanduser(),
        data_path=args.data_path.expanduser(),
        mapper_path=args.mapper.expanduser(),
        output_dir=(args.output_dir or default_output_dir(pair.key)).expanduser(),
        device=args.device,
        epochs=args.epochs,
        rank=args.rank,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation=args.gradient_accumulation,
        max_grad_norm=args.max_grad_norm,
        patience=args.patience,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        objective=args.objective,
        nonchoice_margin=args.nonchoice_margin,
        stability_anchor_weight=args.stability_anchor_weight,
        max_invalid_rate=args.max_invalid_rate,
        min_promotion_accuracy_gain=args.min_promotion_accuracy_gain,
        pair_key=pair.key,
    )
    config.validate()
    return config


def main(argv: Sequence[str] | None = None) -> int:
    summary = train(parse_args(argv))
    print(
        "JCODE_CHECKPOINT "
        + json.dumps(
            {
                "message": "selected residual checkpoint",
                "best_epoch": summary["best_epoch"],
                "validation_actual_accuracy": summary[
                    "best_validation_actual_greedy_accuracy"
                ],
                "checkpoint": summary["best_checkpoint"],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
