from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch

from .residual_rollout import oracle_forced_kl32

ObjectiveName = Literal["source_teacher_kl"]


@dataclass(frozen=True)
class SourceTeacherResidualConfig:
    """Immutable training/evaluation recipe for later Qwen3-32B -> 8B residual runs."""

    sample_manifest: Path
    ridge_checkpoint: Path
    residual_checkpoint: Path | None
    mapper_path: Path
    mapper_digest: str
    source_teacher_pin: str
    target_decoder_pin: str
    architecture: dict[str, Any]
    feature_mode: str
    objective: ObjectiveName = "source_teacher_kl"
    native_8b_anchor_weight: float = 0.0
    kv_mse_warmstart_weight: float = 0.0
    source_device: str = "auto"
    target_device: str = "auto"

    def validate(self) -> None:
        if self.objective != "source_teacher_kl":
            raise ValueError("objective must be 'source_teacher_kl'")
        if self.native_8b_anchor_weight < 0:
            raise ValueError("native_8b_anchor_weight must be non-negative")
        if self.kv_mse_warmstart_weight < 0:
            raise ValueError("kv_mse_warmstart_weight must be non-negative")
        if not self.mapper_digest:
            raise ValueError("mapper_digest is required")
        if self.architecture.get("kind") != "mlp":
            raise ValueError("source-teacher nonlinear residual requires architecture kind 'mlp'")
        for path_name in ("sample_manifest", "ridge_checkpoint", "mapper_path"):
            if not isinstance(getattr(self, path_name), Path):
                raise TypeError(f"{path_name} must be a pathlib.Path")

    def checkpoint_metadata(self) -> dict[str, Any]:
        self.validate()
        return {
            "objective": self.objective,
            "native_8b_anchor_weight": self.native_8b_anchor_weight,
            "kv_mse_warmstart_weight": self.kv_mse_warmstart_weight,
            "source_teacher_pin": self.source_teacher_pin,
            "target_decoder_pin": self.target_decoder_pin,
            "mapper_digest": self.mapper_digest,
            "architecture": dict(self.architecture),
            "feature_mode": self.feature_mode,
        }


def validate_identical_token_ids(source_token_ids: torch.Tensor, target_token_ids: torch.Tensor) -> None:
    if source_token_ids.shape != target_token_ids.shape or not torch.equal(source_token_ids, target_token_ids):
        raise ValueError("source and target token IDs must be identical")


def teacher_greedy_tokens(teacher_logits: torch.Tensor) -> torch.Tensor:
    """Return teacher-greedy rollout tokens from logits shaped [batch, steps, vocab]."""

    if teacher_logits.ndim != 3:
        raise ValueError("teacher_logits must have shape [batch, steps, vocab]")
    return teacher_logits.argmax(dim=-1)


def append_forced_tokens(prefix_token_ids: torch.Tensor, forced_tokens: torch.Tensor) -> torch.Tensor:
    if prefix_token_ids.ndim != 2 or forced_tokens.ndim != 2:
        raise ValueError("prefix_token_ids and forced_tokens must have shape [batch, steps]")
    if prefix_token_ids.shape[0] != forced_tokens.shape[0]:
        raise ValueError("batch sizes differ")
    return torch.cat((prefix_token_ids, forced_tokens.to(prefix_token_ids.device)), dim=1)


def kl_objective_mixture(
    *,
    student_logits: torch.Tensor,
    source_teacher_logits: torch.Tensor,
    native_8b_logits: torch.Tensor | None = None,
    native_8b_anchor_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute teacher KL plus native-8B KL for the same residual candidate.

    The source and native logits are fixed teachers. Only ``student_logits`` may
    receive gradients, which prevents accidentally optimizing either reference
    model or anchoring a different candidate rollout.
    """

    if native_8b_anchor_weight < 0:
        raise ValueError("native_8b_anchor_weight must be non-negative")
    source_kl = oracle_forced_kl32(student_logits, source_teacher_logits.detach())
    total = source_kl
    native_kl = None
    if native_8b_anchor_weight:
        if native_8b_logits is None:
            raise ValueError("native-8B logits are required when anchor weight is positive")
        native_kl = oracle_forced_kl32(student_logits, native_8b_logits.detach())
        total = total + native_8b_anchor_weight * native_kl
    metrics = {"source_teacher_kl": float(source_kl.detach().cpu())}
    if native_kl is not None:
        metrics["native_8b_kl"] = float(native_kl.detach().cpu())
    metrics["loss"] = float(total.detach().cpu())
    return total, metrics


def kv_mse_warmstart_loss(
    residual_cache: Sequence[Any],
    target_cache: Sequence[Any],
) -> torch.Tensor:
    """Reusable optional KV-MSE warmstart objective for CacheLayer-like objects."""

    if len(residual_cache) != len(target_cache):
        raise ValueError("cache layer counts differ")
    losses = []
    for residual_layer, target_layer in zip(residual_cache, target_cache, strict=True):
        losses.append(torch.nn.functional.mse_loss(residual_layer.keys, target_layer.keys))
        losses.append(torch.nn.functional.mse_loss(residual_layer.values, target_layer.values))
    if not losses:
        raise ValueError("at least one cache layer is required")
    return torch.stack(losses).mean()


def rollout_token_parity_checked(
    *,
    source_token_ids: torch.Tensor,
    target_token_ids: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """Pure token-forcing primitive that is device agnostic and cache/model free."""

    validate_identical_token_ids(source_token_ids, target_token_ids)
    return append_forced_tokens(target_token_ids, teacher_greedy_tokens(teacher_logits))
