"""``kvt bench``: prefill speedup timing of exactly the scored prompts and the evaluated map (rule 6); not run now.
Owner: phase 3 (integration). STUB."""

from __future__ import annotations

from collections.abc import Mapping

_OWNER = "phase 3: kvt/bench.py"


def bench(pair: str, map_name: str, eval_id: str) -> Mapping[str, object]:
    raise NotImplementedError(_OWNER)
