"""Fixtures of tests/data.

* ``roots``: fresh ``KVT_HOT`` / ``KVT_DURABLE`` temp roots (pins are written under the hot root).
* ``task_hot``: ``roots`` with the ``eval-raw`` pin pointing at this node's ``~/.cache/huggingface/kvt-raw`` (the
  frozen task-split files); skips when it is absent (the task goldens then run on the pod).
* ``qwen_tok``: the Qwen3 tokenizer from the local HF hub cache (tokenizer files only).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from g_data_util import RAW, tokenizer


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    hot = tmp_path / "hot"
    hot.mkdir()
    monkeypatch.setenv("KVT_HOT", str(hot))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return hot


@pytest.fixture
def task_hot(roots: Path) -> Path:
    if not (RAW / "taskdata").is_dir():
        pytest.skip("task-split files not on this node (task goldens run on the pod)")
    (roots / "data").mkdir(exist_ok=True)
    (roots / "data" / "eval-raw").symlink_to(RAW)
    return roots


@pytest.fixture(scope="session")
def qwen_tok():  # noqa: ANN201
    return tokenizer("qwen3-1.7b")
