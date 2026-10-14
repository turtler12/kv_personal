"""Target-only post-cache SDPA activation recomputation for Transformers 4.57.3.

Qwen updates its mutable cache before dispatching through ``AttentionInterface``.
Registering this function as an attention implementation therefore checkpoints
only the pure SDPA kernel.  Cache mutation is deliberately outside the closure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import inspect
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint
import transformers
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface
from transformers.modeling_utils import AttentionInterface


ATTENTION_ALIAS = "sdpa_recompute_kv"
TRANSFORMERS_VERSION = "4.57.3"


@dataclass
class _Counters:
    wrapper_calls: int = 0
    masked_calls: int = 0
    delegated_calls: int = 0
    checkpointed_calls: int = 0
    kernel_forward_calls: int = 0
    kernel_recompute_calls: int = 0


_COUNTERS = _Counters()


def reset_attention_recompute_counters() -> None:
    """Reset process-local diagnostic counters before a bounded run."""

    global _COUNTERS
    _COUNTERS = _Counters()


def attention_recompute_counters() -> dict[str, int]:
    """Return a snapshot suitable for immutable run metadata."""

    return asdict(_COUNTERS)


def _source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def attention_recompute_policy() -> dict[str, Any]:
    """Describe the fixed numerical boundary and its local provenance."""

    return {
        "schema": "scale72-attention-recompute-policy/v1",
        "alias": ATTENTION_ALIAS,
        "transformers_version": TRANSFORMERS_VERSION,
        "checkpoint_use_reentrant": False,
        "checkpoint_boundary": "attention-interface-after-cache-update",
        "kernel": f"{sdpa_attention_forward.__module__}.{sdpa_attention_forward.__name__}",
        "kernel_source_sha256": hashlib.sha256(
            inspect.getsource(sdpa_attention_forward).encode("utf-8")
        ).hexdigest(),
        "module_source_sha256": _source_sha256(),
        "dropout": 0.0,
        "scope": "qwen-target-only",
    }


def sdpa_recompute_kv_forward(
    module: torch.nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    """Delegate exact SDPA or recompute it during backward without cache replay."""

    _COUNTERS.wrapper_calls += 1
    if attention_mask is not None:
        _COUNTERS.masked_calls += 1
    if float(dropout) != 0.0:
        raise ValueError("sdpa_recompute_kv requires dropout=0")

    needs_grad = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (query, key, value)
    )
    if not needs_grad:
        _COUNTERS.delegated_calls += 1
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )

    _COUNTERS.checkpointed_calls += 1
    invocation = 0

    def run_sdpa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        nonlocal invocation
        invocation += 1
        if invocation == 1:
            _COUNTERS.kernel_forward_calls += 1
        else:
            _COUNTERS.kernel_recompute_calls += 1
        return sdpa_attention_forward(
            module,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )[0]

    output = checkpoint(run_sdpa, query, key, value, use_reentrant=False)
    return output, None


def register_attention_recompute() -> dict[str, Any]:
    """Register attention and the *same* SDPA mask factory under the alias."""

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"{ATTENTION_ALIAS} requires transformers=={TRANSFORMERS_VERSION}, "
            f"found {transformers.__version__}"
        )
    sdpa_mask = AttentionMaskInterface._global_mapping["sdpa"]
    existing_attention = AttentionInterface._global_mapping.get(ATTENTION_ALIAS)
    existing_mask = AttentionMaskInterface._global_mapping.get(ATTENTION_ALIAS)
    if existing_attention not in (None, sdpa_recompute_kv_forward):
        raise RuntimeError(f"attention alias {ATTENTION_ALIAS!r} is already occupied")
    if existing_mask not in (None, sdpa_mask):
        raise RuntimeError(f"mask alias {ATTENTION_ALIAS!r} is already occupied")
    AttentionInterface.register(ATTENTION_ALIAS, sdpa_recompute_kv_forward)
    AttentionMaskInterface.register(ATTENTION_ALIAS, sdpa_mask)
    return attention_recompute_registration()


def attention_recompute_registration() -> dict[str, Any]:
    """Fail closed unless both global registries contain the intended objects."""

    attention = AttentionInterface._global_mapping.get(ATTENTION_ALIAS)
    mask = AttentionMaskInterface._global_mapping.get(ATTENTION_ALIAS)
    sdpa_mask = AttentionMaskInterface._global_mapping.get("sdpa")
    registered = attention is sdpa_recompute_kv_forward and mask is sdpa_mask
    return {
        **attention_recompute_policy(),
        "registered": registered,
        "attention_callable": getattr(attention, "__qualname__", None),
        "mask_is_sdpa_mask": mask is sdpa_mask,
        "counters": attention_recompute_counters(),
    }


__all__ = [
    "ATTENTION_ALIAS",
    "TRANSFORMERS_VERSION",
    "attention_recompute_counters",
    "attention_recompute_policy",
    "attention_recompute_registration",
    "register_attention_recompute",
    "reset_attention_recompute_counters",
    "sdpa_recompute_kv_forward",
]
