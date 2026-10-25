"""Private KVT_HOT / KVT_DURABLE roots for every perf-equivalence test (loading a model reads the roots)."""

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    monkeypatch.setenv("KVT_SLOT_CACHE", "on")      # these tests cover the slot cache (default off)
    yield
