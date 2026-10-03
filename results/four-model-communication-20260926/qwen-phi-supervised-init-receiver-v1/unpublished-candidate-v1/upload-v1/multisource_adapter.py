"""Fixed multisource receiver adapter, initializer, and treatment control."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
from typing import Any

import torch
from torch import nn

from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]


PRIMARY = (1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
           23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35)
DEPTH = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17,
         18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35)
TREATED = tuple(i for i, (primary, depth) in enumerate(zip(PRIMARY, DEPTH, strict=True))
                if depth not in {primary, 0})
UNTREATED = tuple(i for i in range(32) if i not in TREATED)
COMPANION_SEED = 2026100205
CONTROL_SEED = 2026100207
EXPECTED_PARAMETERS = 110_444_544
COMPANION_PARAMETERS = 13_107_200
BACKWARD_ERROR_MAX = 1e-10
COPIED_BUFFERS = (
    "selected", "x_mean", "x_scale", "y_mean", "y_scale",
    "companion_targets", "companion_selected", "companion_mean", "companion_scale",
)


class MultisourceAdapterError(RuntimeError):
    """The prospective multisource treatment contract changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _tensor_digest(value: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    payload = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header + b"\0" + payload).hexdigest()


def _layer_manifest(adapter: MultisourcePositionAwareAdapter, layer: int) -> dict[str, str]:
    """Hash every parameter/buffer slice owned by one target layer."""
    values: dict[str, Any] = {
        "encoder": adapter.encoder[layer],
        "decoder": adapter.decoder[layer],
        "bias": adapter.bias[layer],
        "residual_down": adapter.residual_down[layer],
        "residual_up": adapter.residual_up[layer],
        "film_scale_weight": adapter.film_scale_weight[layer],
        "film_scale_bias": adapter.film_scale_bias[layer],
        "film_shift_weight": adapter.film_shift_weight[layer],
        "film_shift_bias": adapter.film_shift_bias[layer],
        "selected": adapter.selected[layer],
        "x_mean": adapter.x_mean[layer],
        "x_scale": adapter.x_scale[layer],
        "y_mean": adapter.y_mean[layer],
        "y_scale": adapter.y_scale[layer],
    }
    if layer in TREATED:
        slot = TREATED.index(layer)
        values.update({
            "companion_encoder": adapter.companion_encoder[slot],
            "companion_selected": adapter.companion_selected[slot],
            "companion_mean": adapter.companion_mean[slot],
            "companion_scale": adapter.companion_scale[slot],
        })
    return {name: _tensor_digest(value) for name, value in values.items()}


def _backward_error(matrix: Any, coefficient: Any, rhs: Any) -> float:
    residual = torch.linalg.vector_norm(matrix @ coefficient - rhs)
    denominator = (
        torch.linalg.vector_norm(matrix) * torch.linalg.vector_norm(coefficient)
        + torch.linalg.vector_norm(rhs)
    )
    residual_value, denominator_value = float(residual.item()), float(denominator.item())
    if denominator_value == 0.0:
        return 0.0 if residual_value == 0.0 else math.inf
    return residual_value / denominator_value


class MultisourcePositionAwareAdapter(PositionAwareAdapter):
    """Primary-plus-anchor adapter with a compact fixed companion path."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        companion_seed = kwargs.pop("companion_seed", COMPANION_SEED)
        if companion_seed not in (COMPANION_SEED, CONTROL_SEED):
            raise MultisourceAdapterError("companion seed changed")
        super().__init__(*args, **kwargs)
        if self.dimensions != {
            "source_layers": 36, "source_width": 2048, "target_layers": 32,
            "target_width": 6144, "rank": 256, "residual_rank": 64,
        }:
            raise MultisourceAdapterError("multisource dimensions changed")
        self.selected.copy_(torch.tensor(PRIMARY, dtype=self.selected.dtype))
        self.register_buffer("companion_targets", torch.tensor(TREATED, dtype=torch.long))
        self.register_buffer(
            "companion_selected", torch.tensor([DEPTH[i] for i in TREATED], dtype=torch.long)
        )
        shape = (len(TREATED), 1, self.dimensions["source_width"])
        self.register_buffer("companion_mean", torch.zeros(shape))
        self.register_buffer("companion_scale", torch.ones(shape))
        generator = torch.Generator(device="cpu").manual_seed(companion_seed)
        values = torch.randn(
            len(TREATED), self.dimensions["source_width"], self.dimensions["rank"],
            generator=generator,
        ) / self.dimensions["source_width"] ** 0.5
        self.companion_encoder = nn.Parameter(values)
        if sum(value.numel() for value in self.parameters()) != EXPECTED_PARAMETERS:
            raise MultisourceAdapterError("multisource parameter count changed")

    def encode(self, source: Any) -> Any:
        latent = super().encode(source)
        companion = source[self.companion_selected].float()
        companion = (companion - self.companion_mean) / self.companion_scale
        addition = torch.bmm(companion, self.companion_encoder)
        return latent.index_add(0, self.companion_targets, addition)

    def initialize(
        self,
        captures: Sequence[Mapping[str, Any]],
        ridge: float = 0.01,
        maximum_tokens: int = 16_384,
    ) -> list[dict[str, Any]]:
        """Fit the declared combined latent using the guarded FP64 solve."""
        solve_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        return initialize_multisource(
            self,
            captures,
            solve_device=solve_device,
            ridge=ridge,
            maximum_tokens=maximum_tokens,
        )


def _layer_training_tensors(
    captures: Sequence[Mapping[str, Any]], target_layer: int, maximum_tokens: int
) -> tuple[Any, Any | None, Any]:
    xs, companions, ys = [], [], []
    per_document = max(1, maximum_tokens // len(captures))
    for capture in captures:
        source, target = capture["source"], capture["target"]
        if (
            not isinstance(source, torch.Tensor)
            or not isinstance(target, torch.Tensor)
            or source.device.type != "cpu"
            or target.device.type != "cpu"
            or not bool(torch.isfinite(source).all())
            or not bool(torch.isfinite(target).all())
            or source.shape[1] != target.shape[1]
        ):
            raise MultisourceAdapterError("initializer captures are not aligned")
        indices = torch.linspace(
            0, source.shape[1] - 1, min(per_document, source.shape[1])
        ).long()
        xs.append(torch.cat((source[PRIMARY[target_layer], indices], source[0, indices]), -1))
        if target_layer in TREATED:
            companions.append(source[DEPTH[target_layer], indices])
        ys.append(target[target_layer, indices])
    result = (
        torch.cat(xs).float(),
        None if not companions else torch.cat(companions).float(),
        torch.cat(ys).float(),
    )
    if result[0].shape[0] < 2:
        raise MultisourceAdapterError("initializer requires at least two rows")
    return result


@torch.no_grad()
def _initialize_layer(
    adapter: MultisourcePositionAwareAdapter,
    captures: Sequence[Mapping[str, Any]],
    *,
    target_layer: int,
    solve_device: str = "cuda:0",
    ridge: float = 0.01,
    maximum_tokens: int = 16_384,
) -> dict[str, Any]:
    pre_manifest = _layer_manifest(adapter, target_layer)
    x, companion, y = _layer_training_tensors(captures, target_layer, maximum_tokens)
    xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    xscale = x.std(0, keepdim=True).clamp_min(0.01)
    yscale = y.std(0, keepdim=True).clamp_min(0.01)
    latent = ((x - xm) / xscale) @ adapter.encoder[target_layer]
    companion_slot = None
    if target_layer in TREATED:
        companion_slot = TREATED.index(target_layer)
        assert companion is not None
        cm = companion.mean(0, keepdim=True)
        cs = companion.std(0, keepdim=True).clamp_min(0.01)
        latent = latent + ((companion - cm) / cs) @ adapter.companion_encoder[companion_slot]
        adapter.companion_mean[companion_slot].copy_(cm)
        adapter.companion_scale[companion_slot].copy_(cs)
    normalized_target = (y - ym) / yscale
    ridge_diagonal = ridge * int(x.shape[0])

    # Preserve the accepted initializer's exact float32 system, then solve
    # that system in float64 on the requested backend.
    gram32 = latent.T @ latent
    gram32.diagonal().add_(ridge_diagonal)
    rhs32 = latent.T @ normalized_target
    matrix64 = gram32.to(solve_device, dtype=torch.float64)
    rhs64 = rhs32.to(solve_device, dtype=torch.float64)
    coefficient64 = torch.linalg.solve(matrix64, rhs64)
    backward_error = _backward_error(matrix64, coefficient64, rhs64)
    coefficient = coefficient64.to(device="cpu", dtype=torch.float32)
    residual = latent @ coefficient - normalized_target
    mse = float(residual.square().mean().item())
    latent64 = latent.to(solve_device, dtype=torch.float64)
    target64 = normalized_target.to(solve_device, dtype=torch.float64)
    regularized = float(
        (
            (latent64 @ coefficient64 - target64).square().sum()
            + ridge_diagonal * coefficient64.square().sum()
        ).item()
    )
    zero_objective = float(target64.square().sum().item())
    if (
        not bool(torch.isfinite(coefficient).all())
        or not all(math.isfinite(value) for value in (backward_error, mse, regularized))
        or backward_error > BACKWARD_ERROR_MAX
        or regularized > zero_objective + 1e-10 * max(1.0, zero_objective)
    ):
        raise MultisourceAdapterError("initializer numerical evidence failed")
    adapter.decoder[target_layer].copy_(coefficient)
    adapter.x_mean[target_layer].copy_(xm)
    adapter.x_scale[target_layer].copy_(xscale)
    adapter.y_mean[target_layer].copy_(ym)
    adapter.y_scale[target_layer].copy_(yscale)
    row = {
        "arm": "multisource",
        "mapping_sha256": canonical(list(PRIMARY)),
        "layer": target_layer,
        "source_layer": PRIMARY[target_layer],
        "primary_source_layer": PRIMARY[target_layer],
        "companion_source_layer": None if companion_slot is None else DEPTH[target_layer],
        "treated": companion_slot is not None,
        "rows": int(x.shape[0]),
        "ridge": ridge,
        "ridge_diagonal": ridge_diagonal,
        "gram_float32_sha256": _tensor_digest(gram32),
        "rhs_float32_sha256": _tensor_digest(rhs32),
        "coefficient_float64_sha256": _tensor_digest(coefficient64),
        "coefficient_float32_sha256": _tensor_digest(coefficient),
        "backward_error": backward_error,
        "backward_error_maximum": BACKWARD_ERROR_MAX,
        "backward_error_pass": True,
        "regularized_training_objective": regularized,
        "zero_coefficient_training_objective": zero_objective,
        "objective_to_zero_ratio": regularized / zero_objective if zero_objective else 0.0,
        "objective_no_worse_than_zero": True,
        "objective_no_worse_than_zero_with_1e_10_tolerance": True,
        "normalized_mse": mse,
        "postcast_normalized_mse": mse,
        "finite": True,
        "pre_layer_manifest": pre_manifest,
        "post_layer_manifest": _layer_manifest(adapter, target_layer),
    }
    if str(solve_device).startswith("cuda"):
        del matrix64, rhs64, coefficient64, latent64, target64
        torch.cuda.synchronize()
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_workspaces is not None:
            clear_workspaces()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    return row


@torch.no_grad()
def initialize_multisource(
    adapter: MultisourcePositionAwareAdapter,
    captures: Sequence[Mapping[str, Any]],
    *,
    solve_device: str = "cuda:0",
    ridge: float = 0.01,
    maximum_tokens: int = 16_384,
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Fit all layers and return replayable numerical evidence."""
    if not captures or ridge != 0.01 or maximum_tokens != 16_384:
        raise MultisourceAdapterError("initializer configuration changed")
    rows = []
    for layer in range(32):
        row = _initialize_layer(
            adapter,
            captures,
            target_layer=layer,
            solve_device=solve_device,
            ridge=ridge,
            maximum_tokens=maximum_tokens,
        )
        if evidence_sink is not None:
            evidence_sink(row)
        rows.append(row)
    return rows


def build_multisource_untrained_control(
    parent: MultisourcePositionAwareAdapter,
    *,
    seed: int = CONTROL_SEED,
) -> tuple[MultisourcePositionAwareAdapter, dict[str, Any]]:
    """Build the exact-subclass fresh control and copy normalization only."""
    if type(parent) is not MultisourcePositionAwareAdapter or seed != CONTROL_SEED:
        raise MultisourceAdapterError("untrained control contract changed")
    parameters = dict(parent.named_parameters())
    buffers = dict(parent.named_buffers())
    if set(buffers) != set(COPIED_BUFFERS):
        raise MultisourceAdapterError("multisource buffer inventory changed")
    device = next(iter(parameters.values())).device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        control = MultisourcePositionAwareAdapter(
            **parent.dimensions, companion_seed=CONTROL_SEED
        )
    control = control.to(device=device, dtype=torch.float32)
    control_parameters = dict(control.named_parameters())
    control_buffers = dict(control.named_buffers())
    if set(control_parameters) != set(parameters):
        raise MultisourceAdapterError("multisource parameter inventory changed")
    with torch.no_grad():
        for name in COPIED_BUFFERS:
            control_buffers[name].copy_(buffers[name].to(device=device))
    if any(
        parameters[name].data_ptr() == control_parameters[name].data_ptr()
        for name in parameters
    ) or any(buffers[name].data_ptr() == control_buffers[name].data_ptr() for name in buffers):
        raise MultisourceAdapterError("untrained control aliases endpoint storage")
    control.eval().requires_grad_(False)
    if any(not bool(torch.isfinite(value).all()) for value in control_parameters.values()):
        raise MultisourceAdapterError("untrained control is nonfinite")
    metadata = {
        "schema": "qwen-phi-multisource-untrained-control/v1",
        "seed": seed,
        "companion_seed": CONTROL_SEED,
        "adapter_class": "MultisourcePositionAwareAdapter",
        "copied_buffers": list(COPIED_BUFFERS),
        "fresh_trainable_parameter_names": sorted(parameters),
        "fresh_trainable_parameters": EXPECTED_PARAMETERS,
        "companion_target_layers": list(TREATED),
        "companion_source_layers": [DEPTH[i] for i in TREATED],
        "companion_parameter_count": COMPANION_PARAMETERS,
        "normalization_sha256": canonical({
            name: _tensor_digest(control_buffers[name])
            for name in COPIED_BUFFERS
        }),
        "endpoint_parameters_copied": False,
        "buffer_storage_aliased": False,
        "parameter_storage_aliased": False,
        "all_parameters_frozen": True,
        "finite": True,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    return control, metadata
