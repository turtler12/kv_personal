"""tests/attn_calib: KVT roots in a temporary directory for the whole module (module-scoped model fixtures load
through ``kvt.paths``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(root / "hot"))
        mp.setenv("KVT_DURABLE", str(root / "durable"))
        yield root
