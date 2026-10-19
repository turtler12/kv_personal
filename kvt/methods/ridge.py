"""Ridge building blocks: SPD solve, solves from moments (centered / uncentered / intercept), single-source R^2 layer
scores, relative-depth bands. Owner: agent C (phase 2). STUB."""

from __future__ import annotations

from torch import Tensor

from kvt.stats.base import GroupMoments

_OWNER = "agent C: kvt/methods/ridge.py"


def solve_spd(gram: Tensor, rhs: Tensor, lam: float, *, dtype: str = "float32") -> Tensor:
    raise NotImplementedError(_OWNER)


def relative_depth_band(target_layer: int, n_source: int, n_target: int, nu: int) -> tuple[int, ...]:
    """The ``nu`` source layers nearest t*(S-1)/(T-1) (ties -> lower index), ascending."""
    raise NotImplementedError(_OWNER)


def ridge_from_moments(m: GroupMoments, x_index: Tensor, target_slot: str, target_layer_pos: int, *, lam: float,
                       center: bool, intercept: bool, solve_dtype: str) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """(W, x_mean, y_mean) of one (target layer, slot) from the group moments over the feature indices ``x_index``."""
    raise NotImplementedError(_OWNER)


def single_source_r2(m: GroupMoments, target_slot: str, *, lam: float) -> Tensor:
    """[T_layers, S_layers] mean R^2 of each single source layer for each target layer (layer scoring probes)."""
    raise NotImplementedError(_OWNER)
