"""Tensor parallelism (``docs/TP.md``): ``tp`` is the process-wide :class:`~kvt.dist.group.TensorParallel` singleton.

A speed knob only: nothing here enters a key, and at world 1 (until ``tp.init_from_env()``) every collective is the
identity, so a single-GPU model runs the plain code path.
"""

from __future__ import annotations

from kvt.dist.group import LockstepError, TensorParallel

tp = TensorParallel()

__all__ = ["LockstepError", "TensorParallel", "tp"]
