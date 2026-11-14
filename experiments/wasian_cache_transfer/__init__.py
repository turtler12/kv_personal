"""Reusable Qwen 3.5 -> Qwen 3.8 SlotMap smoke experiment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runner import ExperimentConfig

__all__ = ["ExperimentConfig", "main", "run_experiment"]


def __getattr__(name: str) -> Any:
    """Lazily expose runner APIs without preloading the ``-m`` entry point."""
    if name in __all__:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
