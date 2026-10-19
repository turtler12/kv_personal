"""Every kvt module imports (stubs included); the frozen base modules expose their interfaces."""

from __future__ import annotations

import importlib
import pkgutil

import kvt

SKIP = {"kvt.__main__"}  # runs the CLI on import


def _modules() -> list[str]:
    return sorted(m.name for m in pkgutil.walk_packages(kvt.__path__, "kvt.") if m.name not in SKIP)


def test_every_module_imports() -> None:
    names = _modules()
    assert len(names) > 60
    for name in names:
        importlib.import_module(name)


def test_method_registries_complete() -> None:
    from kvt.methods.base import STAGE1, STAGE2, load_plugins

    load_plugins()
    assert set(STAGE1) == {"reldepth_ridge", "topk_ridge", "recolor", "rwridge"}
    assert set(STAGE2) == {"kl_distill", "attn_calib"}
