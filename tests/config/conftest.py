"""Fixtures of tests/config: a tiny ``configs/`` tree (``cfg_tree.FILES``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from cfg_tree import FILES, write


@pytest.fixture
def cfg_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The fixture tree under ``tmp_path/configs``; chat formats stubbed to the names the models use."""
    root = tmp_path / "configs"
    for rel, text in FILES.items():
        write(root, rel, text)
    monkeypatch.setattr("kvt.models.chat.FORMATS", {"qwen3": SimpleNamespace(supports_thinking=True,
                                                                             think_open="<think>")})
    return root
