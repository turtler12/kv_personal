"""Fail-closed initialization helpers for the frozen direct-map training arm.

These helpers are deliberately CPU-only.  The caller must reset RNG state before
constructing either the target runtime or adapter, then strict-load the common
step-2,496 state through :func:`load_common_state_with_direct_map` before moving
the adapter to CUDA, constructing an optimizer, or running a forward pass.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

SEED = 2026100222
NORMALIZED_DEPTH_MAP = (
    0,
    1,
    2,
    3,
    4,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    31,
    32,
    33,
    34,
    35,
)
DIRECT_MAP = (
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
)
DIRECT_MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"


class DirectMapInitializationError(RuntimeError):
    """The common state or frozen initialization contract was not satisfied."""


def _canonical_map_sha256(values: Sequence[int]) -> str:
    payload = json.dumps(list(values), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tensor_sha256(tensor: Any, torch: Any) -> str:
    detached = tensor.detach()
    if str(detached.device) != "cpu":
        raise DirectMapInitializationError("initialization state must remain on CPU")
    raw = detached.contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _state_manifest(adapter: Any, torch: Any) -> dict[str, dict[str, Any]]:
    parameter_names = {name for name, _ in adapter.named_parameters()}
    buffer_names = {name for name, _ in adapter.named_buffers()}
    if parameter_names & buffer_names:
        raise DirectMapInitializationError("parameter and buffer names overlap")
    manifest: dict[str, dict[str, Any]] = {}
    for name, value in adapter.state_dict().items():
        if name in parameter_names:
            kind = "parameter"
        elif name in buffer_names:
            kind = "buffer"
        else:
            raise DirectMapInitializationError(f"unclassified state entry: {name}")
        manifest[name] = {
            "kind": kind,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": _tensor_sha256(value, torch),
        }
    return manifest


def _validate_frozen_map(values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise DirectMapInitializationError("direct map must be an integer sequence")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise DirectMapInitializationError("direct map entries must be integers")
    frozen = tuple(values)
    if frozen != DIRECT_MAP:
        raise DirectMapInitializationError("direct map differs from the frozen map")
    if _canonical_map_sha256(frozen) != DIRECT_MAP_SHA256:
        raise DirectMapInitializationError("frozen direct-map digest mismatch")
    return frozen


def load_common_state_with_direct_map(
    adapter: Any,
    common_state: Mapping[str, Any],
    *,
    torch: Any,
    direct_map: Sequence[int] = DIRECT_MAP,
) -> dict[str, Any]:
    """Strict-load common2496 and replace only its CPU int64 ``selected`` buffer.

    The returned proof contains shapes, dtypes, and digests only.  It contains no
    tensors or tensor values and is safe to serialize as ordinary metadata.
    """

    frozen_map = _validate_frozen_map(direct_map)
    checkpoint_selected = common_state.get("selected")
    if checkpoint_selected is None:
        raise DirectMapInitializationError("common state has no selected entry")
    if (
        str(checkpoint_selected.device) != "cpu"
        or checkpoint_selected.dtype != torch.int64
        or list(checkpoint_selected.shape) != [len(NORMALIZED_DEPTH_MAP)]
        or tuple(int(value) for value in checkpoint_selected.tolist())
        != NORMALIZED_DEPTH_MAP
    ):
        raise DirectMapInitializationError(
            "common state selected entry must be the CPU int64 normalized-depth map"
        )
    adapter.load_state_dict(common_state, strict=True)

    buffers = dict(adapter.named_buffers())
    parameters = dict(adapter.named_parameters())
    if "selected" not in buffers or "selected" in parameters:
        raise DirectMapInitializationError("selected must be a registered buffer")
    selected = buffers["selected"]
    if str(selected.device) != "cpu":
        raise DirectMapInitializationError("selected must be overridden on CPU")
    if selected.dtype != torch.int64:
        raise DirectMapInitializationError("selected must be int64")
    if list(selected.shape) != [len(NORMALIZED_DEPTH_MAP)]:
        raise DirectMapInitializationError("selected must have shape [40]")
    if tuple(int(value) for value in selected.tolist()) != NORMALIZED_DEPTH_MAP:
        raise DirectMapInitializationError(
            "common checkpoint selected buffer is not normalized depth"
        )

    before = _state_manifest(adapter, torch)
    selected.copy_(torch.tensor(frozen_map, dtype=torch.int64, device="cpu"))
    after = _state_manifest(adapter, torch)

    if before.keys() != after.keys():
        raise DirectMapInitializationError("state entries changed during override")
    changed = [name for name in before if before[name] != after[name]]
    if changed != ["selected"]:
        raise DirectMapInitializationError(
            f"override changed forbidden state entries: {changed}"
        )
    if tuple(int(value) for value in selected.tolist()) != frozen_map:
        raise DirectMapInitializationError("direct-map buffer copy did not persist")
    if selected.dtype != torch.int64 or str(selected.device) != "cpu":
        raise DirectMapInitializationError("selected buffer contract changed")
    if frozen_map[0] != 0:
        raise DirectMapInitializationError("source-layer-zero anchor changed")

    unchanged = [name for name in after if name != "selected"]
    return {
        "schema": "qwen-granite-direct-map-initialization-proof/v1",
        "strict_common_state_loaded": True,
        "override_stage": "cpu-before-device-optimizer-forward",
        "changed_state_entries": ["selected"],
        "unchanged_state_entry_count": len(unchanged),
        "unchanged_parameter_count": sum(
            after[name]["kind"] == "parameter" for name in unchanged
        ),
        "unchanged_buffer_count": sum(
            after[name]["kind"] == "buffer" for name in unchanged
        ),
        "selected": {
            "kind": "buffer",
            "shape": [len(frozen_map)],
            "dtype": "torch.int64",
            "device": "cpu",
            "source0_anchor": True,
            "before_sha256": before["selected"]["sha256"],
            "after_sha256": after["selected"]["sha256"],
            "canonical_map_sha256": DIRECT_MAP_SHA256,
        },
        "unchanged_state_manifest_sha256": hashlib.sha256(
            json.dumps(
                {name: after[name] for name in unchanged},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }


def _rng_digests(states: Sequence[Any], torch: Any) -> list[str]:
    return [_tensor_sha256(state, torch) for state in states]


def reset_training_rng(*, torch: Any, seed: int = SEED) -> dict[str, Any]:
    """Reset CPU and all visible-CUDA RNGs at the construction boundary."""

    if isinstance(seed, bool) or seed != SEED:
        raise DirectMapInitializationError("training seed differs from the frozen seed")
    before_cpu = _tensor_sha256(torch.random.get_rng_state(), torch)
    before_cuda = _rng_digests(torch.cuda.get_rng_state_all(), torch)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    after_cpu = _tensor_sha256(torch.random.get_rng_state(), torch)
    after_cuda = _rng_digests(torch.cuda.get_rng_state_all(), torch)
    if len(before_cuda) != len(after_cuda):
        raise DirectMapInitializationError("visible CUDA RNG state count changed")
    return {
        "schema": "qwen-granite-direct-map-rng-reset-proof/v1",
        "seed": SEED,
        "lifecycle_boundary": "before-runtime-and-adapter-construction",
        "cpu": {"before_sha256": before_cpu, "after_sha256": after_cpu},
        "visible_cuda_device_count": len(after_cuda),
        "cuda": [
            {"index": index, "before_sha256": old, "after_sha256": new}
            for index, (old, new) in enumerate(
                zip(before_cuda, after_cuda, strict=True)
            )
        ],
    }


T = TypeVar("T")


def reset_rng_then_construct(
    constructor: Callable[[], T], *, torch: Any, seed: int = SEED
) -> tuple[T, dict[str, Any]]:
    """Guarantee the frozen RNG reset occurs before caller-owned construction."""

    proof = reset_training_rng(torch=torch, seed=seed)
    return constructor(), proof
