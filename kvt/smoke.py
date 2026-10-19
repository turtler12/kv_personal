"""GPU smokes per model / pair (S1 slot round trip, S2 map parity, ...). Owner: phase 3 (integration). STUB."""

from __future__ import annotations

from collections.abc import Mapping

_OWNER = "phase 3: kvt/smoke.py"


def smoke_model(name: str) -> Mapping[str, object]:
    raise NotImplementedError(_OWNER)
