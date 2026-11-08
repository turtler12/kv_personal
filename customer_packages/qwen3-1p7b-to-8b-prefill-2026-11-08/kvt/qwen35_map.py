"""Structured state maps for Qwen3.5-style hybrid attention caches.

This module deliberately does not import Transformers or a model implementation.  It maps
objects that expose a ``layers`` sequence whose layers look like either:

* full attention: ``keys``/``values`` (``key``/``value`` are also accepted), or
* linear attention: ``conv_states[0]``/``recurrent_states[0]`` (singular tensor
  attributes are also accepted).

The convolution and recurrent maps mix source layers and heads while sharing the same
mixer over feature, lag, and recurrent-cell coordinates.  Full-attention K/V maps are
ordinary linear maps over source-layer features.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "qwen35-hybrid-v1"
ATTENTION = "attention"
LINEAR = "linear"
SAME_PHASE_ALIGNMENT = "same-phase"
LOCAL_MONOTONE_TOPK_ALIGNMENT = "local-monotone-topk"
LAYER_ALIGNMENT_CHOICES = (SAME_PHASE_ALIGNMENT, LOCAL_MONOTONE_TOPK_ALIGNMENT)
SLOTS = (
    "attn_key",
    "attn_value",
    "linear_conv_q",
    "linear_conv_k",
    "linear_conv_v",
    "linear_recurrent",
)
CORRECTION_FACTORS = ("a", "b")
RECURRENT_COORDINATE_SIDES = ("left", "right")
RECURRENT_COORDINATE_SHARED = "shared"
RECURRENT_COORDINATE_QK_VALUE_GROUPED = "qk_value_grouped"
RECURRENT_COORDINATE_MODES = (
    RECURRENT_COORDINATE_SHARED,
    RECURRENT_COORDINATE_QK_VALUE_GROUPED,
)
ATTENTION_KEY_SPACES = ("cache", "content")
_ATTENTION_SEQUENCE_CHUNK = 128

_TYPE_ALIASES = {
    "attention": ATTENTION,
    "attn": ATTENTION,
    "full": ATTENTION,
    "full_attention": ATTENTION,
    "self_attention": ATTENTION,
    "linear": LINEAR,
    "linear_attention": LINEAR,
    "gated_deltanet": LINEAR,
    "gated_delta_net": LINEAR,
    "deltanet": LINEAR,
    "delta_net": LINEAR,
}


def canonical_layer_type(value: str) -> str:
    """Return ``attention`` or ``linear`` for common Qwen3.5 layer-type names."""

    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _TYPE_ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"unsupported Qwen3.5 layer type: {value!r}") from exc


def same_type_proportional_bands(
    source_layer_types: Sequence[str],
    target_layer_types: Sequence[str],
    width: int = 4,
    *,
    preserve_linear_phase: bool = True,
    linear_phase_count: int = 3,
) -> list[tuple[int, ...]]:
    """Choose relative-depth source bands for every target layer.

    Attention layers are aligned within the attention-only depth axis.  Linear layers are
    aligned within the linear-only depth axis and, by default, only read source layers with
    the same phase in each three-layer DeltaNet group.  The nearest ``width`` eligible
    source layers are returned in source-layer order.
    """

    if width <= 0:
        raise ValueError("width must be positive")
    if linear_phase_count <= 0:
        raise ValueError("linear_phase_count must be positive")
    source_types = tuple(canonical_layer_type(value) for value in source_layer_types)
    target_types = tuple(canonical_layer_type(value) for value in target_layer_types)
    if not source_types:
        raise ValueError("source_layer_types must not be empty")

    source_by_type = {
        kind: [index for index, layer_type in enumerate(source_types) if layer_type == kind]
        for kind in (ATTENTION, LINEAR)
    }
    target_by_type = {
        kind: [index for index, layer_type in enumerate(target_types) if layer_type == kind]
        for kind in (ATTENTION, LINEAR)
    }
    bands: list[tuple[int, ...] | None] = [None] * len(target_types)
    for kind in (ATTENTION, LINEAR):
        source_indices = source_by_type[kind]
        target_indices = target_by_type[kind]
        if target_indices and not source_indices:
            raise ValueError(f"target has {kind} layers but source does not")
        source_rank = {layer: rank for rank, layer in enumerate(source_indices)}
        target_rank = {layer: rank for rank, layer in enumerate(target_indices)}
        for target_layer in target_indices:
            eligible = source_indices
            proportional_rank = target_rank[target_layer]
            proportional_count = len(target_indices)
            if kind == LINEAR and preserve_linear_phase:
                phase = target_rank[target_layer] % linear_phase_count
                eligible = [
                    layer
                    for layer in source_indices
                    if source_rank[layer] % linear_phase_count == phase
                ]
                if not eligible:
                    raise ValueError(f"no source linear layers for phase {phase}")
                phase_targets = [
                    layer
                    for layer in target_indices
                    if target_rank[layer] % linear_phase_count == phase
                ]
                proportional_rank = phase_targets.index(target_layer)
                proportional_count = len(phase_targets)
            if proportional_count <= 1:
                center = (len(eligible) - 1) / 2.0
            else:
                center = proportional_rank * (len(eligible) - 1) / (proportional_count - 1)
            chosen = sorted(
                range(len(eligible)), key=lambda candidate: (abs(candidate - center), candidate)
            )[: min(width, len(eligible))]
            bands[target_layer] = tuple(eligible[index] for index in sorted(chosen))
    return [band if band is not None else () for band in bands]


def same_type_local_monotone_topk_bands(
    source_layer_types: Sequence[str],
    target_layer_types: Sequence[str],
    width: int = 4,
) -> list[tuple[int, ...]]:
    """Choose local monotone top-k bands on each same-type depth axis.

    Unlike :func:`same_type_proportional_bands`' default DeltaNet alignment, linear
    layers are not split into three phase classes. Every target layer instead
    selects the nearest ``width`` same-type source layers around its proportional
    depth. The selected source ranks are contiguous and their endpoints move
    monotonically with target depth.
    """

    return same_type_proportional_bands(
        source_layer_types,
        target_layer_types,
        width=width,
        preserve_linear_phase=False,
    )


def stage1_layer_bands(
    source_layer_types: Sequence[str],
    target_layer_types: Sequence[str],
    width: int = 4,
    *,
    alignment: str = SAME_PHASE_ALIGNMENT,
) -> list[tuple[int, ...]]:
    """Select stage-1 source bands using a named, CLI-safe alignment strategy."""

    if alignment == SAME_PHASE_ALIGNMENT:
        return same_type_proportional_bands(
            source_layer_types,
            target_layer_types,
            width=width,
        )
    if alignment == LOCAL_MONOTONE_TOPK_ALIGNMENT:
        return same_type_local_monotone_topk_bands(
            source_layer_types,
            target_layer_types,
            width=width,
        )
    choices = ", ".join(LAYER_ALIGNMENT_CHOICES)
    raise ValueError(f"unknown layer alignment {alignment!r}; expected one of: {choices}")


# A shorter alias is convenient in campaign scripts and keeps the intent explicit.
proportional_layer_bands = same_type_proportional_bands


def weight_name(target_layer: int, slot: str) -> str:
    if slot not in SLOTS:
        raise ValueError(f"unknown Qwen3.5 map slot: {slot!r}")
    return f"layer.{int(target_layer)}.{slot}"


def correction_name(target_layer: int, slot: str, factor: str) -> str:
    """Canonical tensor name for one per-slot low-rank correction factor."""

    if slot not in SLOTS:
        raise ValueError(f"unknown Qwen3.5 map slot: {slot!r}")
    factor = str(factor).lower()
    if factor not in CORRECTION_FACTORS:
        raise ValueError(f"unknown Qwen3.5 correction factor: {factor!r}")
    return f"{weight_name(target_layer, slot)}.correction_{factor}"


def recurrent_coordinate_name(target_layer: int, side: str, factor: str) -> str:
    """Canonical tensor name for a recurrent-coordinate transform factor."""

    side = str(side).lower()
    factor = str(factor).lower()
    if side not in RECURRENT_COORDINATE_SIDES:
        raise ValueError(f"unknown Qwen3.5 recurrent coordinate side: {side!r}")
    if factor not in CORRECTION_FACTORS:
        raise ValueError(f"unknown Qwen3.5 correction factor: {factor!r}")
    return f"{weight_name(target_layer, 'linear_recurrent')}.coordinate_{side}_{factor}"


@dataclass
class Qwen35Map:
    """A complete or partial Qwen3.5 hybrid-state mapper artifact.

    Canonical tensor names are ``layer.<target>.<slot>``.  Attention weights support
    ``[band * head_dim, head_dim]`` (same head independently) and
    ``[band * source_heads * head_dim, target_heads * head_dim]`` (all heads jointly).
    Structured convolution/recurrent mixers use
    ``[band * source_heads, target_heads]`` and are shared over all remaining axes.
    Recurrent slots may additionally carry low-rank near-identity transforms over the
    final two recurrent-coordinate axes. The legacy mode shares both transforms across
    value heads; ``qk_value_grouped`` ties the left transform by QK group and gives each
    value head its own right transform.
    """

    source_model_id: str
    source_revision: str
    target_model_id: str
    target_revision: str
    source_layer_types: Sequence[str]
    target_layer_types: Sequence[str]
    source_layers: Sequence[Sequence[int]]
    weights: dict[str, Any]
    source_attention_heads: int = 4
    target_attention_heads: int = 4
    attention_head_dim: int = 256
    source_linear_qk_heads: int = 16
    target_linear_qk_heads: int = 16
    source_linear_value_heads: int = 32
    target_linear_value_heads: int = 48
    linear_head_dim: int = 128
    conv_kernel_size: int = 4
    metadata: dict[str, Any] = field(default_factory=dict)
    format_version: str = FORMAT

    def __post_init__(self) -> None:
        self.source_layer_types = tuple(
            canonical_layer_type(value) for value in self.source_layer_types
        )
        self.target_layer_types = tuple(
            canonical_layer_type(value) for value in self.target_layer_types
        )
        self.source_layers = tuple(tuple(int(index) for index in band) for band in self.source_layers)
        self.weights = dict(self.weights)
        self.metadata = dict(self.metadata)
        if self.format_version != FORMAT:
            raise ValueError(f"unsupported Qwen3.5 map format: {self.format_version!r}")
        if len(self.source_layers) != len(self.target_layer_types):
            raise ValueError("source_layers must have one band per target layer")
        dimensions = (
            self.source_attention_heads,
            self.target_attention_heads,
            self.attention_head_dim,
            self.source_linear_qk_heads,
            self.target_linear_qk_heads,
            self.source_linear_value_heads,
            self.target_linear_value_heads,
            self.linear_head_dim,
            self.conv_kernel_size,
        )
        if any(int(value) <= 0 for value in dimensions):
            raise ValueError("all head, dimension, and kernel sizes must be positive")
        for target_layer, band in enumerate(self.source_layers):
            if not band:
                raise ValueError(f"target layer {target_layer} has an empty source band")
            expected_type = self.target_layer_types[target_layer]
            for source_layer in band:
                if not 0 <= source_layer < len(self.source_layer_types):
                    raise ValueError(
                        f"source layer {source_layer} for target {target_layer} is out of range"
                    )
                if self.source_layer_types[source_layer] != expected_type:
                    raise ValueError(
                        f"target layer {target_layer} ({expected_type}) reads source layer "
                        f"{source_layer} ({self.source_layer_types[source_layer]})"
                    )
        self._validate_corrections()
        self._validate_recurrent_coordinate_corrections()
        self._validate_attention_key_space()

    def _validate_attention_key_space(self) -> None:
        """Validate the opt-in metadata used to map keys before RoPE."""

        key_space = str(self.metadata.get("attention_key_space", "cache"))
        if key_space not in ATTENTION_KEY_SPACES:
            raise ValueError(f"unsupported attention key space: {key_space!r}")
        if key_space == "cache":
            return
        for side in ("source", "target"):
            value = self.metadata.get(f"{side}_attention_rope")
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"content-space attention mapping requires {side}_attention_rope metadata"
                )
            theta = float(value.get("theta", 0.0))
            rotary_dim = int(value.get("rotary_dim", 0))
            if theta <= 0:
                raise ValueError(f"{side} attention RoPE theta must be positive")
            if rotary_dim <= 0 or rotary_dim > self.attention_head_dim or rotary_dim % 2:
                raise ValueError(
                    f"{side} attention rotary_dim must be positive, even, and no larger than "
                    f"head_dim={self.attention_head_dim}"
                )

    def _validate_corrections(self) -> None:
        """Require paired rank-2 factors whose product matches the structured base slot."""

        for target_layer, kind in enumerate(self.target_layer_types):
            slots = ("attn_key", "attn_value") if kind == ATTENTION else (
                "linear_conv_q",
                "linear_conv_k",
                "linear_conv_v",
                "linear_recurrent",
            )
            for slot in slots:
                a = self.weights.get(correction_name(target_layer, slot, "a"))
                b = self.weights.get(correction_name(target_layer, slot, "b"))
                if (a is None) != (b is None):
                    raise ValueError(
                        f"target layer {target_layer} {slot} correction needs both A and B"
                    )
                if a is None:
                    continue
                base = self.tensor(target_layer, slot)
                if base.ndim != 2 or a.ndim != 2 or b.ndim != 2:
                    raise ValueError(
                        f"target layer {target_layer} {slot} low-rank correction requires rank-2 tensors"
                    )
                if a.shape[0] != base.shape[0] or b.shape[1] != base.shape[1]:
                    raise ValueError(
                        f"target layer {target_layer} {slot} correction shapes "
                        f"{tuple(a.shape)} @ {tuple(b.shape)} do not match base {tuple(base.shape)}"
                    )
                if a.shape[1] != b.shape[0] or a.shape[1] < 1:
                    raise ValueError(
                        f"target layer {target_layer} {slot} correction rank mismatch: "
                        f"{tuple(a.shape)} @ {tuple(b.shape)}"
                    )

    def _validate_recurrent_coordinate_corrections(self) -> None:
        """Validate optional near-identity transforms over both recurrent cell axes."""

        mode = self.recurrent_coordinate_mode
        if mode == RECURRENT_COORDINATE_QK_VALUE_GROUPED:
            if self.target_linear_value_heads % self.target_linear_qk_heads:
                raise ValueError(
                    "qk-value-grouped recurrent coordinates require target value heads "
                    "to be divisible by target QK heads"
                )
        for target_layer, kind in enumerate(self.target_layer_types):
            factors = {
                (side, factor): self.weights.get(
                    recurrent_coordinate_name(target_layer, side, factor)
                )
                for side in RECURRENT_COORDINATE_SIDES
                for factor in CORRECTION_FACTORS
            }
            present = {key for key, value in factors.items() if value is not None}
            if not present:
                continue
            if kind != LINEAR:
                raise ValueError(
                    f"target layer {target_layer} recurrent coordinate correction requires a linear layer"
                )
            if len(present) != len(factors):
                raise ValueError(
                    f"target layer {target_layer} recurrent coordinate correction needs "
                    "left/right A and B factors"
                )
            for side in RECURRENT_COORDINATE_SIDES:
                a = factors[(side, "a")]
                b = factors[(side, "b")]
                groups = (
                    1
                    if mode == RECURRENT_COORDINATE_SHARED
                    else (
                        self.target_linear_qk_heads
                        if side == "left"
                        else self.target_linear_value_heads
                    )
                )
                ndim = 2 if mode == RECURRENT_COORDINATE_SHARED else 3
                if a.ndim != ndim or b.ndim != ndim:
                    raise ValueError(
                        f"target layer {target_layer} recurrent coordinate {side} correction "
                        f"requires rank-{ndim} tensors in {mode!r} mode"
                    )
                expected_a_prefix = (
                    () if mode == RECURRENT_COORDINATE_SHARED else (groups,)
                )
                expected_b_prefix = expected_a_prefix
                if (
                    tuple(a.shape[:-2]) != expected_a_prefix
                    or tuple(b.shape[:-2]) != expected_b_prefix
                    or a.shape[-2] != self.linear_head_dim
                    or b.shape[-1] != self.linear_head_dim
                ):
                    expected_axes = (
                        f"{self.linear_head_dim}x{self.linear_head_dim} recurrent axes"
                        if mode == RECURRENT_COORDINATE_SHARED
                        else (
                            f"{groups} group(s) of {self.linear_head_dim}x"
                            f"{self.linear_head_dim} recurrent axes"
                        )
                    )
                    raise ValueError(
                        f"target layer {target_layer} recurrent coordinate {side} correction "
                        f"shapes {tuple(a.shape)} @ {tuple(b.shape)} do not match "
                        f"{expected_axes}"
                    )
                if a.shape[-1] != b.shape[-2] or a.shape[-1] < 1:
                    raise ValueError(
                        f"target layer {target_layer} recurrent coordinate {side} correction "
                        f"rank mismatch: {tuple(a.shape)} @ {tuple(b.shape)}"
                    )

    @property
    def recurrent_coordinate_mode(self) -> str:
        """Coordinate parameterization, defaulting to the legacy shared transform."""

        mode = str(self.metadata.get("recurrent_coordinate_mode", RECURRENT_COORDINATE_SHARED))
        if mode not in RECURRENT_COORDINATE_MODES:
            raise ValueError(f"unsupported recurrent coordinate mode: {mode!r}")
        return mode

    @property
    def n_target(self) -> int:
        return len(self.target_layer_types)

    def tensor(self, target_layer: int, slot: str, *, optional: bool = False) -> Any | None:
        """Look up a tensor, accepting a few pre-canonical naming variants."""

        names = (
            weight_name(target_layer, slot),
            f"{target_layer}.{slot}",
            f"{slot}.{target_layer}",
        )
        for name in names:
            if name in self.weights:
                return self.weights[name]
        if optional:
            return None
        raise KeyError(f"missing weight for target layer {target_layer} slot {slot}")

    def correction(self, target_layer: int, slot: str) -> tuple[Any, Any] | None:
        """Return the optional structured ``A @ B`` correction for one slot."""

        a = self.weights.get(correction_name(target_layer, slot, "a"))
        b = self.weights.get(correction_name(target_layer, slot, "b"))
        return None if a is None else (a, b)

    def recurrent_coordinate_correction(
        self, target_layer: int
    ) -> tuple[tuple[Any, Any], tuple[Any, Any]] | None:
        """Return optional low-rank left/right recurrent-coordinate transforms."""

        left_a = self.weights.get(recurrent_coordinate_name(target_layer, "left", "a"))
        if left_a is None:
            return None
        return (
            (
                left_a,
                self.weights[recurrent_coordinate_name(target_layer, "left", "b")],
            ),
            (
                self.weights[recurrent_coordinate_name(target_layer, "right", "a")],
                self.weights[recurrent_coordinate_name(target_layer, "right", "b")],
            ),
        )

    def digest(self) -> str:
        """Return a deterministic SHA-256 over artifact metadata and exact tensor bytes."""

        h = hashlib.sha256()
        h.update(
            json.dumps(
                self._description(), sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8")
        )
        for name in sorted(self.weights):
            tensor = self.weights[name].detach().to("cpu").contiguous()
            h.update(name.encode("utf-8"))
            h.update(str(tensor.dtype).encode("ascii"))
            h.update(str(tuple(tensor.shape)).encode("ascii"))
            h.update(tensor.view(-1).view(_torch().uint8).numpy().tobytes())
        return h.hexdigest()

    def to(self, device: Any = None, dtype: Any | None = None) -> "Qwen35Map":
        """Return a copy whose weights have been moved to ``device``/``dtype``."""

        kwargs = {} if dtype is None else {"dtype": dtype}
        return Qwen35Map(
            source_model_id=self.source_model_id,
            source_revision=self.source_revision,
            target_model_id=self.target_model_id,
            target_revision=self.target_revision,
            source_layer_types=self.source_layer_types,
            target_layer_types=self.target_layer_types,
            source_layers=self.source_layers,
            weights={name: tensor.to(device=device, **kwargs) for name, tensor in self.weights.items()},
            source_attention_heads=self.source_attention_heads,
            target_attention_heads=self.target_attention_heads,
            attention_head_dim=self.attention_head_dim,
            source_linear_qk_heads=self.source_linear_qk_heads,
            target_linear_qk_heads=self.target_linear_qk_heads,
            source_linear_value_heads=self.source_linear_value_heads,
            target_linear_value_heads=self.target_linear_value_heads,
            linear_head_dim=self.linear_head_dim,
            conv_kernel_size=self.conv_kernel_size,
            metadata=self.metadata,
            format_version=self.format_version,
        )

    def save(self, path: str | Path) -> None:
        """Atomically save the map with a verified digest.

        Safetensors is used when installed.  A tensor-only ``torch.save`` container is the
        dependency-free fallback, which keeps this module usable in CPU test environments.
        """

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "qwen35_map": FORMAT,
            "artifact_json": json.dumps(
                self._description(), sort_keys=True, separators=(",", ":"), default=str
            ),
            "digest": self.digest(),
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
            ) as handle:
                temporary = Path(handle.name)
            tensors = {
                name: tensor.detach().to("cpu").contiguous()
                for name, tensor in self.weights.items()
            }
            try:
                from safetensors.torch import save_file
            except ImportError:
                _torch().save({"metadata": metadata, "tensors": tensors}, temporary)
            else:
                save_file(tensors, str(temporary), metadata=metadata)
            os.replace(temporary, destination)
            temporary = None
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def _description(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "source_model_id": self.source_model_id,
            "source_revision": self.source_revision,
            "target_model_id": self.target_model_id,
            "target_revision": self.target_revision,
            "source_layer_types": list(self.source_layer_types),
            "target_layer_types": list(self.target_layer_types),
            "source_layers": [list(band) for band in self.source_layers],
            "source_attention_heads": self.source_attention_heads,
            "target_attention_heads": self.target_attention_heads,
            "attention_head_dim": self.attention_head_dim,
            "source_linear_qk_heads": self.source_linear_qk_heads,
            "target_linear_qk_heads": self.target_linear_qk_heads,
            "source_linear_value_heads": self.source_linear_value_heads,
            "target_linear_value_heads": self.target_linear_value_heads,
            "linear_head_dim": self.linear_head_dim,
            "conv_kernel_size": self.conv_kernel_size,
            "metadata": self.metadata,
            "weight_shapes": {
                name: list(tensor.shape) for name, tensor in sorted(self.weights.items())
            },
            "weight_dtypes": {
                name: str(tensor.dtype) for name, tensor in sorted(self.weights.items())
            },
        }

    @classmethod
    def from_tensors(
        cls, tensors: Mapping[str, Any], metadata: Mapping[str, str]
    ) -> "Qwen35Map":
        if metadata.get("qwen35_map") != FORMAT:
            raise ValueError(f"not a {FORMAT} artifact: {metadata.get('qwen35_map')!r}")
        try:
            description = json.loads(metadata["artifact_json"])
        except KeyError as exc:
            raise ValueError("Qwen3.5 map is missing artifact_json metadata") from exc
        description.pop("weight_shapes", None)
        description.pop("weight_dtypes", None)
        artifact = cls(weights=dict(tensors), **description)
        expected = metadata.get("digest")
        if expected and artifact.digest() != expected:
            raise ValueError("Qwen3.5 map digest mismatch (corrupt artifact?)")
        return artifact


# Descriptive alias for callers that prefer the generic artifact terminology.
Qwen35MapArtifact = Qwen35Map


def load(path: str | Path, *, device: str | Any = "cpu", dtype: Any | None = None) -> Qwen35Map:
    """Load and verify a :class:`Qwen35Map` artifact."""

    path = Path(path)
    with path.open("rb") as handle:
        torch_container = handle.read(4) == b"PK\x03\x04"
    if torch_container:
        payload = _torch().load(path, map_location=device, weights_only=True)
        if not isinstance(payload, Mapping) or set(payload) != {"metadata", "tensors"}:
            raise ValueError("not a Qwen3.5 tensor artifact")
        tensors = payload["tensors"]
        metadata = payload["metadata"]
    else:
        try:
            from safetensors import safe_open
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("loading this Qwen3.5 map requires safetensors") from exc
        tensors = load_file(str(path), device=str(device))
        with safe_open(str(path), framework="pt", device=str(device)) as handle:
            metadata = dict(handle.metadata() or {})
    artifact = Qwen35Map.from_tensors(tensors, metadata)
    return artifact if dtype is None else artifact.to(device=device, dtype=dtype)


load_map = load


@dataclass
class Qwen35StateLayer:
    """Minimal receiver-state layer returned when no target cache template is supplied."""

    layer_type: str
    key: Any | None = None
    value: Any | None = None
    conv_state: Any | None = None
    recurrent_state: Any | None = None

    @property
    def keys(self) -> Any | None:
        return self.key

    @property
    def values(self) -> Any | None:
        return self.value

    @property
    def conv_states(self) -> dict[int, Any | None]:
        return {0: self.conv_state}

    @property
    def recurrent_states(self) -> dict[int, Any | None]:
        return {0: self.recurrent_state}


@dataclass
class Qwen35MappedState:
    """Minimal duck-typed hybrid cache returned by :func:`map_state`."""

    layers: list[Qwen35StateLayer]
    layer_types: tuple[str, ...]
    sequence_length: int | None = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return int(self.sequence_length or 0)


def map_state(
    artifact: Qwen35Map,
    source_state: Any,
    target_state: Any | None = None,
    *,
    device: Any | None = None,
    dtype: Any | None = None,
    compute_dtype: Any | None = None,
    copy_target: bool = False,
) -> Any:
    """Map a duck-typed source Qwen3.5 cache into receiver-native state shapes.

    When ``target_state`` is supplied, its layer objects are populated in place and the
    same cache is returned.  This is the path for a pre-created Transformers DynamicCache.
    Set ``copy_target`` to avoid mutating the supplied template.  Without a target template,
    a small dependency-free :class:`Qwen35MappedState` is returned.
    """

    source_layers = _cache_layers(source_state)
    if len(source_layers) != len(artifact.source_layer_types):
        raise ValueError(
            f"source cache has {len(source_layers)} layers, artifact expects "
            f"{len(artifact.source_layer_types)}"
        )
    destination = copy.deepcopy(target_state) if target_state is not None and copy_target else target_state
    target_layers = _cache_layers(destination) if destination is not None else None
    if target_layers is not None and len(target_layers) != artifact.n_target:
        raise ValueError(
            f"target cache has {len(target_layers)} layers, artifact expects {artifact.n_target}"
        )

    outputs: list[Qwen35StateLayer] = []
    sequence_length = _sequence_length(source_state, source_layers, artifact.source_layer_types)
    for target_index, (target_type, band) in enumerate(
        zip(artifact.target_layer_types, artifact.source_layers, strict=True)
    ):
        target_layer = None if target_layers is None else target_layers[target_index]
        if target_type == ATTENTION:
            source_keys = [_read_slot(source_layers[index], "attn_key") for index in band]
            source_values = [_read_slot(source_layers[index], "attn_value") for index in band]
            key = _apply_attention(
                source_keys,
                artifact.tensor(target_index, "attn_key"),
                artifact.correction(target_index, "attn_key"),
                artifact,
                target_index,
                "attn_key",
                compute_dtype=compute_dtype,
            )
            value = _apply_attention(
                source_values,
                artifact.tensor(target_index, "attn_value"),
                artifact.correction(target_index, "attn_value"),
                artifact,
                target_index,
                "attn_value",
                compute_dtype=compute_dtype,
            )
            key = _place_output(
                key, target_layer, "attn_key", source_keys[0], device=device, dtype=dtype
            )
            value = _place_output(
                value, target_layer, "attn_value", source_values[0], device=device, dtype=dtype
            )
            if target_layer is None:
                outputs.append(Qwen35StateLayer(ATTENTION, key=key, value=value))
            else:
                initializer = getattr(target_layer, "lazy_initialization", None)
                if callable(initializer) and not bool(getattr(target_layer, "is_initialized", False)):
                    initializer(key, value)
                _write_slot(target_layer, "attn_key", key)
                _write_slot(target_layer, "attn_value", value)
                _mark_attention_initialized(target_layer, key)
        else:
            source_conv = [_read_slot(source_layers[index], "linear_conv") for index in band]
            source_recurrent = [
                _read_slot(source_layers[index], "linear_recurrent") for index in band
            ]
            conv = _map_conv(
                artifact,
                target_index,
                source_conv,
                compute_dtype=compute_dtype,
            )
            recurrent = _apply_mixer(
                source_recurrent,
                artifact.tensor(target_index, "linear_recurrent"),
                artifact.correction(target_index, "linear_recurrent"),
                artifact.source_linear_value_heads,
                artifact.target_linear_value_heads,
                label=f"target layer {target_index} recurrent",
                compute_dtype=compute_dtype,
            )
            recurrent = _apply_recurrent_coordinate_correction(
                recurrent,
                artifact.recurrent_coordinate_correction(target_index),
                artifact.linear_head_dim,
                mode=artifact.recurrent_coordinate_mode,
                qk_heads=artifact.target_linear_qk_heads,
                label=f"target layer {target_index} recurrent",
                compute_dtype=compute_dtype,
            )
            conv = _place_output(
                conv, target_layer, "linear_conv", source_conv[0], device=device, dtype=dtype
            )
            recurrent = _place_output(
                recurrent,
                target_layer,
                "linear_recurrent",
                source_recurrent[0],
                device=device,
                dtype=dtype,
            )
            if target_layer is None:
                outputs.append(
                    Qwen35StateLayer(
                        LINEAR, conv_state=conv, recurrent_state=recurrent
                    )
                )
            else:
                _write_slot(target_layer, "linear_conv", conv)
                _write_slot(target_layer, "linear_recurrent", recurrent)
                _mark_linear_initialized(target_layer, conv)

    if destination is None:
        return Qwen35MappedState(outputs, tuple(artifact.target_layer_types), sequence_length)
    _copy_sequence_metadata(destination, source_state, sequence_length)
    return destination


def _map_conv(
    artifact: Qwen35Map,
    target_index: int,
    source_conv: Sequence[Any],
    *,
    compute_dtype: Any | None,
) -> Any:
    expected_channels = (
        2 * artifact.source_linear_qk_heads + artifact.source_linear_value_heads
    ) * artifact.linear_head_dim
    for tensor in source_conv:
        if tensor.ndim != 3:
            raise ValueError(
                f"linear conv state must be [batch, channels, lag], got {tuple(tensor.shape)}"
            )
        if tensor.shape[1] != expected_channels:
            raise ValueError(
                f"linear conv state has {tensor.shape[1]} channels, expected {expected_channels}"
            )
        if tensor.shape[2] != artifact.conv_kernel_size:
            raise ValueError(
                f"linear conv state has lag {tensor.shape[2]}, expected {artifact.conv_kernel_size}"
            )
    q_width = artifact.source_linear_qk_heads * artifact.linear_head_dim
    k_width = q_width
    split_states = [tensor.split((q_width, k_width, tensor.shape[1] - q_width - k_width), dim=1) for tensor in source_conv]
    outputs = []
    for slot_index, (slot, source_heads, target_heads) in enumerate(
        (
            ("linear_conv_q", artifact.source_linear_qk_heads, artifact.target_linear_qk_heads),
            ("linear_conv_k", artifact.source_linear_qk_heads, artifact.target_linear_qk_heads),
            (
                "linear_conv_v",
                artifact.source_linear_value_heads,
                artifact.target_linear_value_heads,
            ),
        )
    ):
        components = [parts[slot_index] for parts in split_states]
        reshaped = [
            tensor.reshape(
                tensor.shape[0], source_heads, artifact.linear_head_dim, tensor.shape[-1]
            )
            for tensor in components
        ]
        mapped = _apply_mixer(
            reshaped,
            artifact.tensor(target_index, slot),
            artifact.correction(target_index, slot),
            source_heads,
            target_heads,
            label=f"target layer {target_index} {slot}",
            compute_dtype=compute_dtype,
        )
        outputs.append(mapped.flatten(1, 2))
    return _torch().cat(outputs, dim=1)


def _apply_attention(
    tensors: Sequence[Any],
    weight: Any,
    correction: tuple[Any, Any] | None,
    artifact: Qwen35Map,
    target_index: int,
    slot: str,
    *,
    compute_dtype: Any | None,
) -> Any:
    torch = _torch()
    if not tensors:
        raise ValueError(f"target layer {target_index} {slot} has no source tensors")
    shape = tuple(tensors[0].shape)
    if len(shape) != 4:
        raise ValueError(f"attention state must be [batch, heads, sequence, dim], got {shape}")
    for tensor in tensors:
        if tuple(tensor.shape) != shape:
            raise ValueError(f"target layer {target_index} {slot} source shapes differ")
    batch, source_heads, sequence, head_dim = shape
    if source_heads != artifact.source_attention_heads or head_dim != artifact.attention_head_dim:
        raise ValueError(
            f"target layer {target_index} {slot} source geometry is "
            f"{source_heads}x{head_dim}, expected "
            f"{artifact.source_attention_heads}x{artifact.attention_head_dim}"
        )
    work_dtype = compute_dtype or weight.dtype
    work = list(tensors)
    content_keys = slot == "attn_key" and artifact.metadata.get("attention_key_space") == "content"
    source_rope = artifact.metadata.get("source_attention_rope") if content_keys else None
    target_rope = artifact.metadata.get("target_attention_rope") if content_keys else None
    weight = weight.to(dtype=work_dtype)
    factors = None
    if correction is not None:
        factors = tuple(value.to(device=weight.device, dtype=work_dtype) for value in correction)
    band = len(work)
    if weight.ndim == 2 and tuple(weight.shape) == (band * head_dim, head_dim):
        if artifact.target_attention_heads != source_heads:
            raise ValueError("head-preserving attention weight cannot change the head count")
        chunks = []
        for start in range(0, sequence, _ATTENTION_SEQUENCE_CHUNK):
            stop = min(sequence, start + _ATTENTION_SEQUENCE_CHUNK)
            parts = [
                tensor[:, :, start:stop, :].to(device=weight.device, dtype=work_dtype)
                for tensor in work
            ]
            if source_rope is not None:
                parts = [
                    rotate_attention_keys(
                        tensor,
                        theta=float(source_rope["theta"]),
                        rotary_dim=int(source_rope["rotary_dim"]),
                        inverse=True,
                        position_offset=start,
                    )
                    for tensor in parts
                ]
            projection_inputs = (*parts, weight, *(factors or ()))

            def project_head_preserving(*inputs: Any) -> Any:
                source_parts = inputs[:band]
                matrix = inputs[band]
                local_factors = inputs[band + 1 :]
                x = torch.cat(source_parts, dim=-1)
                result = x @ matrix
                if local_factors:
                    result = result + (x @ local_factors[0]) @ local_factors[1]
                return result

            if torch.is_grad_enabled() and any(value.requires_grad for value in projection_inputs):
                projected = _activation_checkpoint(project_head_preserving, *projection_inputs)
            else:
                projected = project_head_preserving(*projection_inputs)
            if target_rope is not None:
                projected = rotate_attention_keys(
                    projected,
                    theta=float(target_rope["theta"]),
                    rotary_dim=int(target_rope["rotary_dim"]),
                    position_offset=start,
                )
            chunks.append(projected)
        output = torch.cat(chunks, dim=2)
    else:
        if weight.ndim == 2:
            expected = (
                band * source_heads * head_dim,
                artifact.target_attention_heads * head_dim,
            )
            if tuple(weight.shape) != expected:
                raise ValueError(
                    f"target layer {target_index} {slot} weight is {tuple(weight.shape)}, "
                    f"expected {(band * head_dim, head_dim)} or {expected}"
                )
        elif weight.ndim == 3:
            expected = (
                artifact.target_attention_heads,
                band * source_heads * head_dim,
                head_dim,
            )
            if tuple(weight.shape) != expected:
                raise ValueError(
                    f"target layer {target_index} {slot} weight is {tuple(weight.shape)}, "
                    f"expected {expected}"
                )
        else:
            raise ValueError(f"target layer {target_index} {slot} weight must be rank 2 or 3")

        chunks = []
        for start in range(0, sequence, _ATTENTION_SEQUENCE_CHUNK):
            stop = min(sequence, start + _ATTENTION_SEQUENCE_CHUNK)
            parts = [
                tensor[:, :, start:stop, :].to(device=weight.device, dtype=work_dtype)
                for tensor in work
            ]
            if source_rope is not None:
                parts = [
                    rotate_attention_keys(
                        tensor,
                        theta=float(source_rope["theta"]),
                        rotary_dim=int(source_rope["rotary_dim"]),
                        inverse=True,
                        position_offset=start,
                    )
                    for tensor in parts
                ]
            projection_inputs = (*parts, weight, *(factors or ()))

            def project_joint(
                *inputs: Any,
                _band: int = band,
                _batch: int = batch,
                _length: int = stop - start,
                _source_heads: int = source_heads,
                _head_dim: int = head_dim,
            ) -> Any:
                # Chunk bounds are bound at definition time: under activation
                # checkpointing this closure is re-executed during backward,
                # after the enclosing loop variables have advanced.
                source_parts = inputs[:_band]
                matrix = inputs[_band]
                local_factors = inputs[_band + 1 :]
                x = torch.stack(
                    [tensor.permute(0, 2, 1, 3) for tensor in source_parts], dim=2
                )
                x = x.reshape(_batch, _length, _band * _source_heads * _head_dim)
                if matrix.ndim == 2:
                    result = (x @ matrix).reshape(
                        _batch, _length, artifact.target_attention_heads, _head_dim
                    )
                    if local_factors:
                        result = result + ((x @ local_factors[0]) @ local_factors[1]).reshape(
                            _batch, _length, artifact.target_attention_heads, _head_dim
                        )
                    return result
                return torch.einsum("bsi,hid->bshd", x, matrix)

            if torch.is_grad_enabled() and any(value.requires_grad for value in projection_inputs):
                projected = _activation_checkpoint(project_joint, *projection_inputs)
            else:
                projected = project_joint(*projection_inputs)
            projected = projected.permute(0, 2, 1, 3).contiguous()
            if target_rope is not None:
                projected = rotate_attention_keys(
                    projected,
                    theta=float(target_rope["theta"]),
                    rotary_dim=int(target_rope["rotary_dim"]),
                    position_offset=start,
                )
            chunks.append(projected)
        output = torch.cat(chunks, dim=2)
    return output


def rotate_attention_keys(
    keys: Any,
    *,
    theta: float,
    rotary_dim: int,
    inverse: bool = False,
    position_offset: int = 0,
) -> Any:
    """Apply or remove default partial RoPE on ``[batch, heads, sequence, dim]`` keys.

    Qwen3.5 rotates the first ``rotary_dim`` coordinates using the split-half layout and
    leaves the remaining key coordinates unchanged.  This helper intentionally supports
    only the registered default RoPE used by the pinned Qwen3.5/Qwen3.8 text checkpoints.
    """

    torch = _torch()
    if keys.ndim != 4:
        raise ValueError(f"attention keys must be [batch, heads, sequence, dim], got {tuple(keys.shape)}")
    theta = float(theta)
    rotary_dim = int(rotary_dim)
    if theta <= 0:
        raise ValueError("attention RoPE theta must be positive")
    if rotary_dim <= 0 or rotary_dim > keys.shape[-1] or rotary_dim % 2:
        raise ValueError("attention rotary_dim must be positive, even, and no larger than head_dim")

    frequency_dtype = torch.float64 if keys.dtype == torch.float64 else torch.float32
    indices = torch.arange(0, rotary_dim, 2, device=keys.device, dtype=frequency_dtype)
    inv_freq = theta ** (-indices / rotary_dim)
    if int(position_offset) < 0:
        raise ValueError("attention RoPE position_offset must be non-negative")
    positions = torch.arange(
        int(position_offset),
        int(position_offset) + keys.shape[2],
        device=keys.device,
        dtype=frequency_dtype,
    )
    angles = torch.outer(positions, inv_freq)
    embeddings = torch.cat((angles, angles), dim=-1)
    cos = embeddings.cos().to(dtype=keys.dtype)[None, None, :, :]
    sin = embeddings.sin().to(dtype=keys.dtype)[None, None, :, :]
    if inverse:
        sin = -sin

    rotated = keys[..., :rotary_dim]
    first, second = rotated.chunk(2, dim=-1)
    rotate_half = torch.cat((-second, first), dim=-1)
    rotated = rotated * cos + rotate_half * sin
    return torch.cat((rotated, keys[..., rotary_dim:]), dim=-1)


def _apply_mixer(
    tensors: Sequence[Any],
    mixer: Any,
    correction: tuple[Any, Any] | None,
    source_heads: int,
    target_heads: int,
    *,
    label: str,
    compute_dtype: Any | None,
) -> Any:
    torch = _torch()
    if not tensors:
        raise ValueError(f"{label} has no source tensors")
    shape = tuple(tensors[0].shape)
    if len(shape) < 3 or shape[1] != source_heads:
        raise ValueError(
            f"{label} source tensor must be [batch, {source_heads}, ...], got {shape}"
        )
    if any(tuple(tensor.shape) != shape for tensor in tensors):
        raise ValueError(f"{label} source shapes differ")
    work_dtype = compute_dtype or mixer.dtype
    stacked = torch.stack(
        [tensor.to(device=mixer.device, dtype=work_dtype) for tensor in tensors], dim=1
    )
    flat = stacked.flatten(1, 2)
    if mixer.ndim == 3:
        expected = (target_heads, len(tensors), source_heads)
        if tuple(mixer.shape) != expected:
            raise ValueError(f"{label} mixer is {tuple(mixer.shape)}, expected {expected}")
        matrix = mixer.permute(1, 2, 0).reshape(len(tensors) * source_heads, target_heads)
    elif mixer.ndim == 2:
        matrix = mixer
        expected = (len(tensors) * source_heads, target_heads)
        if tuple(matrix.shape) != expected:
            if tuple(matrix.shape) == expected[::-1]:
                matrix = matrix.T
            else:
                raise ValueError(f"{label} mixer is {tuple(matrix.shape)}, expected {expected}")
    else:
        raise ValueError(f"{label} mixer must be rank 2 or 3")
    matrix = matrix.to(device=flat.device, dtype=work_dtype)
    output = torch.einsum("bi...,io->bo...", flat, matrix)
    if correction is not None:
        a, b = (value.to(device=flat.device, dtype=work_dtype) for value in correction)
        hidden = torch.einsum("bi...,ir->br...", flat, a)
        output = output + torch.einsum("br...,ro->bo...", hidden, b)
    return output


def _apply_recurrent_coordinate_correction(
    tensor: Any,
    correction: tuple[tuple[Any, Any], tuple[Any, Any]] | None,
    head_dim: int,
    *,
    mode: str,
    qk_heads: int,
    label: str,
    compute_dtype: Any | None,
) -> Any:
    """Apply ``(I + A_l B_l) X (I + A_r B_r)`` without materializing either matrix."""

    if correction is None:
        return tensor
    shape = tuple(tensor.shape)
    if len(shape) != 4 or shape[-2:] != (head_dim, head_dim):
        raise ValueError(
            f"{label} coordinate correction expects [batch, heads, {head_dim}, {head_dim}], "
            f"got {shape}"
        )
    torch = _torch()
    work_dtype = compute_dtype or tensor.dtype
    output = tensor.to(dtype=work_dtype)
    (left_a, left_b), (right_a, right_b) = correction
    left_a, left_b, right_a, right_b = (
        value.to(device=output.device, dtype=work_dtype)
        for value in (left_a, left_b, right_a, right_b)
    )
    if mode == RECURRENT_COORDINATE_SHARED:
        left_hidden = torch.einsum("ri,...ij->...rj", left_b, output)
        output = output + torch.einsum("ir,...rj->...ij", left_a, left_hidden)
        right_hidden = torch.einsum("...ij,jr->...ir", output, right_a)
        return output + torch.einsum("...ir,rj->...ij", right_hidden, right_b)
    if mode != RECURRENT_COORDINATE_QK_VALUE_GROUPED:
        raise ValueError(f"unsupported recurrent coordinate mode: {mode!r}")
    value_heads = shape[1]
    if value_heads % qk_heads:
        raise ValueError(
            f"{label} has {value_heads} value heads, not divisible by {qk_heads} QK heads"
        )
    values_per_qk = value_heads // qk_heads
    grouped = output.reshape(shape[0], qk_heads, values_per_qk, head_dim, head_dim)
    left_hidden = torch.einsum("qri,bqvij->bqvrj", left_b, grouped)
    grouped = grouped + torch.einsum("qir,bqvrj->bqvij", left_a, left_hidden)
    output = grouped.reshape(shape)
    right_hidden = torch.einsum("bhij,hjr->bhir", output, right_a)
    return output + torch.einsum("bhir,hrj->bhij", right_hidden, right_b)


def _cache_layers(cache: Any) -> list[Any]:
    if cache is None:
        raise TypeError("cache is None")
    layers = getattr(cache, "layers", cache)
    if isinstance(layers, Mapping):
        layers = [layers[index] for index in sorted(layers)]
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise TypeError("Qwen3.5 cache must expose a layers sequence")
    return list(layers)


def _read_slot(layer: Any, slot: str) -> Any:
    names = {
        "attn_key": ("keys", "key", "key_cache"),
        "attn_value": ("values", "value", "value_cache"),
        "linear_conv": ("conv_states", "conv_state"),
        "linear_recurrent": ("recurrent_states", "recurrent_state"),
    }[slot]
    for name in names:
        if hasattr(layer, name):
            value = getattr(layer, name)
            value = _state_zero(value)
            if value is not None:
                return value
        if isinstance(layer, Mapping) and name in layer:
            value = _state_zero(layer[name])
            if value is not None:
                return value
    raise TypeError(f"cache layer does not expose {slot} state via {names}")


def _state_zero(value: Any) -> Any:
    if isinstance(value, Mapping):
        return value.get(0)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value[0] if value else None
    return value


def _write_slot(layer: Any, slot: str, tensor: Any) -> None:
    names = {
        "attn_key": ("keys", "key", "key_cache"),
        "attn_value": ("values", "value", "value_cache"),
        "linear_conv": ("conv_states", "conv_state"),
        "linear_recurrent": ("recurrent_states", "recurrent_state"),
    }[slot]
    for name in names:
        if isinstance(layer, MutableMapping) and name in layer:
            layer[name] = _replace_state_zero(layer[name], tensor)
            return
        if hasattr(layer, name):
            current = getattr(layer, name)
            try:
                setattr(layer, name, _replace_state_zero(current, tensor))
            except AttributeError:
                if isinstance(current, MutableMapping):
                    current[0] = tensor
                else:
                    raise
            return
    if isinstance(layer, MutableMapping):
        layer[names[0]] = tensor
    else:
        setattr(layer, names[0], tensor)


def _replace_state_zero(current: Any, tensor: Any) -> Any:
    if isinstance(current, MutableMapping):
        current[0] = tensor
        return current
    if isinstance(current, list):
        if current:
            current[0] = tensor
        else:
            current.append(tensor)
        return current
    if isinstance(current, tuple):
        values = list(current)
        if values:
            values[0] = tensor
        else:
            values.append(tensor)
        return type(current)(values)
    return tensor


def _mark_linear_initialized(layer: Any, tensor: Any) -> None:
    for name in ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state"):
        if hasattr(layer, name):
            current = getattr(layer, name)
            if isinstance(current, MutableMapping):
                current[0] = True
            else:
                setattr(layer, name, True)
    if hasattr(layer, "conv_kernel_size"):
        current = getattr(layer, "conv_kernel_size")
        if isinstance(current, MutableMapping):
            current[0] = tensor.shape[-1]
        else:
            setattr(layer, "conv_kernel_size", tensor.shape[-1])
    if hasattr(layer, "device"):
        layer.device = tensor.device
    if hasattr(layer, "dtype"):
        layer.dtype = tensor.dtype


def _mark_attention_initialized(layer: Any, tensor: Any) -> None:
    if hasattr(layer, "is_initialized"):
        layer.is_initialized = True
    if hasattr(layer, "device"):
        layer.device = tensor.device
    if hasattr(layer, "dtype"):
        layer.dtype = tensor.dtype


def _place_output(
    tensor: Any,
    target_layer: Any | None,
    slot: str,
    source_example: Any,
    *,
    device: Any | None,
    dtype: Any | None,
) -> Any:
    template = None
    if target_layer is not None:
        try:
            template = _read_slot(target_layer, slot)
        except TypeError:
            template = None
    output_device = device if device is not None else getattr(template, "device", source_example.device)
    output_dtype = dtype if dtype is not None else getattr(template, "dtype", source_example.dtype)
    return tensor.to(device=output_device, dtype=output_dtype)


def _sequence_length(cache: Any, layers: Sequence[Any], layer_types: Sequence[str]) -> int | None:
    value = getattr(cache, "sequence_length", None)
    if value is not None:
        return int(value)
    getter = getattr(cache, "get_seq_length", None)
    if callable(getter):
        try:
            return int(getter())
        except (TypeError, ValueError):
            pass
    for layer, layer_type in zip(layers, layer_types, strict=True):
        if layer_type == ATTENTION:
            return int(_read_slot(layer, "attn_key").shape[-2])
    return None


def _copy_sequence_metadata(target: Any, source: Any, sequence_length: int | None) -> None:
    if sequence_length is not None and hasattr(target, "sequence_length"):
        try:
            target.sequence_length = sequence_length
        except AttributeError:
            pass
    for name in ("_seen_tokens", "seen_tokens"):
        if hasattr(target, name) and hasattr(source, name):
            try:
                setattr(target, name, getattr(source, name))
            except AttributeError:
                pass


def _torch() -> Any:
    import torch

    return torch


def _activation_checkpoint(function: Any, *inputs: Any) -> Any:
    from torch.utils.checkpoint import checkpoint

    return checkpoint(function, *inputs, use_reentrant=False)


__all__ = [
    "ATTENTION",
    "ATTENTION_KEY_SPACES",
    "FORMAT",
    "LAYER_ALIGNMENT_CHOICES",
    "LINEAR",
    "LOCAL_MONOTONE_TOPK_ALIGNMENT",
    "RECURRENT_COORDINATE_MODES",
    "RECURRENT_COORDINATE_QK_VALUE_GROUPED",
    "RECURRENT_COORDINATE_SHARED",
    "Qwen35Map",
    "Qwen35MapArtifact",
    "Qwen35MappedState",
    "Qwen35StateLayer",
    "canonical_layer_type",
    "correction_name",
    "load",
    "load_map",
    "map_state",
    "proportional_layer_bands",
    "recurrent_coordinate_name",
    "rotate_attention_keys",
    "same_type_local_monotone_topk_bands",
    "same_type_proportional_bands",
    "stage1_layer_bands",
    "SAME_PHASE_ALIGNMENT",
    "weight_name",
]
