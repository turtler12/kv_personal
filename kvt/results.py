"""Read evaluation + timing caches under the CURRENT protocol (shared by plots / reports).

Accuracy filters: transfer results must come from the currently selected mapper (lowest
held-out NRMSE -> its digest), and split (context+tail) benchmarks must use the amortized
context-prefill protocol, so stale results from an older mapper or protocol never mix in.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import cache as cache_mod
from . import store
from .calibration import CalibrationSpec
from .registry import resolve

_AMORTIZED = "amortized-ctx-v1"
_LAMBDA, _STRIDE, _STANDARDIZE = 0.01, 4, False


def selected_digest(prefill: str, decode: str) -> str | None:
    rec = store.find(prefill, decode, lam=_LAMBDA, stride=_STRIDE, standardize=_STANDARDIZE,
                     calib_key=CalibrationSpec(capture_stride=_STRIDE).key())
    return rec.digest if rec else None


def _is_current(components: dict[str, Any], *, digest: str | None = None) -> bool:
    split_row = "prefill" in components  # only split rows carry the amortized tag
    if split_row and components["prefill"] != _AMORTIZED:
        return False
    return digest is None or components.get("mapper_digest") == digest


def _correct(entries: list[dict[str, Any]]) -> list[float]:
    return [float(e["value"]["correct"]) for e in entries
            if isinstance(e.get("value", {}).get("correct"), bool)]


def _split_benchmark(entries: list[dict[str, Any]]) -> bool:
    return any("prefill" in e.get("components", {}) for e in entries)


def native_correct(model: str, benchmark: str) -> list[float]:
    entries = [e for e in cache_mod.native_cache(model, benchmark).data.values()
               if e.get("components", {}).get("model_id") == resolve(model).model_id]
    split = _split_benchmark(entries)
    return _correct([e for e in entries if not split or _is_current(e["components"])])


def transfer_correct(prefill: str, decode: str, benchmark: str, arm: str = "A->B") -> list[float]:
    digest = selected_digest(prefill, decode)
    if digest is None:
        return []
    entries = [e for e in cache_mod.transfer_cache(prefill, decode, benchmark).data.values()
               if e.get("components", {}).get("arm") == arm]
    split = _split_benchmark(entries)
    return _correct([e for e in entries
                     if _is_current(e["components"], digest=digest)
                     and (split or "prefill" not in e["components"])])


def mean_or_none(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


# ---- timing ---------------------------------------------------------------------------------

def _timing_entries(suite: str) -> list[dict[str, Any]]:
    root = cache_mod.CACHE_ROOT / "timing"
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob(f"*/{suite}.json")) if root.exists() else []:
        out.extend(json.loads(path.read_text()).values())
    return out


def _p50s(entries: list[dict[str, Any]], phase: str, who: str, *, prefix: bool = False) -> dict[str, float]:
    out = {}
    for e in entries:
        c, v = e["components"], e["value"]
        if c["phase"] != phase or v.get("oom"):
            continue
        if (c["who"].startswith(who) if prefix else c["who"] == who):
            out[c["item"]] = v["p50_ms"]
    return out


def native_ttft(model: str, suite: str) -> float | None:
    vals = list(_p50s(_timing_entries(suite), "native", model).values())
    return float(np.median(vals)) if vals else None


def transfer_ttft(prefill: str, decode: str, suite: str, split: str) -> float | None:
    """Median over items of A prefill + map + B decode (p50 each), current mapper only."""
    digest = selected_digest(prefill, decode)
    if digest is None:
        return None
    entries = _timing_entries(suite)
    pair = f"{prefill}->{decode}@{digest[:12]}"
    pre = _p50s(entries, f"prefill_{split}", prefill)
    mp = _p50s(entries, f"map_{split}", pair)
    dec = _p50s(entries, f"decode_{split}", pair)
    totals = [pre[i] + mp[i] + dec[i] for i in mp if i in pre and i in dec]
    return float(np.median(totals)) if totals else None
