"""Which fast kernel paths run on this process's GPUs, decided once per process and device and logged.

Directive 5: no fast path may assume a device name or compute capability. Each one is checked on first use per CUDA
device by a tiny call against its reference path, and falls back cleanly when the kernel is missing, raises, or
disagrees (a new capability, e.g. Blackwell 10.0 / 10.3, can ship kernels that fail to build or to run):

==================  ===========================================  ====================================================
fast path           check (owner)                                fallback
==================  ===========================================  ====================================================
SDPA backends       cuDNN / flash / efficient: causal, lower-    the backend leaves ``sdpa_first``'s priority list
                    right GQA, masked and q/k != v head-dim      (math always stays); a shape refusal is fine (SDPA
                    calls, forward + backward, vs math fp32      falls through), any other error or a mismatch drops
                    (``kvt.models.base.sdpa_backends``)          it
flash varlen        the packed stage-2 feed vs per-segment SDPA  one SDPA call per packed segment
                    (``kvt.models.gqa``)
Triton paged        split-KV decode (own + shared-prefix pages)  the gathered-keys reference; no CUDA graphs (they
decode              and the token write vs the reference         need the sync-free Triton path)
                    (``kvt.models.paged``)
Inductor fusion     a compiled RMSNorm vs eager                  the fused pieces stay eager
                    (``kvt.models.fuse``)
fp32-out bf16 GEMM  ``torch.mm(out_dtype=float32)`` vs fp32      bf16 values cast to fp32, fp32 GEMM (same products)
                    (``kvt.gemm.mm32``)
CUDA graphs         the first capture of a decode step           eager decode steps (``kvt.engine.padded``)
                    (``kvt.engine.padded``)
==================  ===========================================  ====================================================

:func:`decide` runs a check once per (name, device) and caches the verdict; :func:`report` lists every verdict (the
pod smoke, ``scratchpads/cleanup/b300_smoke.sh``, prints it). A check never runs inside a CUDA graph capture.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch

log = logging.getLogger(__name__)

_VERDICTS: dict[tuple[str, str], str | None] = {}   # (fast path, device) -> None (works) or why it does not


def _key(name: str, device: torch.device | str) -> tuple[str, str]:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return name, str(dev)


def decide(name: str, device: torch.device | str, check: Callable[[torch.device], str | None]) -> bool:
    """Whether fast path ``name`` runs on ``device``: ``check(device)`` (None = works, else the reason) once per
    process and device, logged (a fallback as a warning). Inside a CUDA graph capture an undecided path is not
    checked and counts as unavailable (every path is decided before the engine captures)."""
    key = _key(name, device)
    if key not in _VERDICTS:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        dev = torch.device(key[1])
        try:
            why = check(dev)
        except Exception as e:  # noqa: BLE001 - any failure of the fast path means: use the fallback
            why = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        _VERDICTS[key] = why
        cap = ".".join(map(str, torch.cuda.get_device_capability(dev))) if dev.type == "cuda" else "-"
        if why is None:
            log.info("kernels: %s on %s (capability %s): fast path", name, key[1], cap)
        else:
            log.warning("kernels: %s on %s (capability %s): FALLBACK (%s)", name, key[1], cap, why)
    return _VERDICTS[key] is None


def record(name: str, device: torch.device | str, why: str | None) -> None:
    """Record a verdict found in use (a failed CUDA graph capture), logged like :func:`decide`'s."""
    key = _key(name, device)
    if _VERDICTS.get(key, "unset") != why:
        _VERDICTS[key] = why
        (log.info if why is None else log.warning)("kernels: %s on %s: %s", name, key[1],
                                                   "fast path" if why is None else f"FALLBACK ({why})")


def failed(name: str, device: torch.device | str) -> bool:
    """Whether fast path ``name`` is known not to work on ``device`` (decided or recorded so far)."""
    return _VERDICTS.get(_key(name, device)) is not None


def report() -> dict[str, str | None]:
    """Every verdict so far: ``"<fast path> @ <device>"`` -> None (fast path) or the fallback reason."""
    return {f"{n} @ {d}": why for (n, d), why in sorted(_VERDICTS.items())}


def close(a: torch.Tensor, b: torch.Tensor, tol: float) -> str | None:
    """None when ``a`` matches the reference ``b`` within ``tol`` of its scale (and is finite), else the error."""
    a, b = a.float(), b.float()
    if not bool(torch.isfinite(a).all()):
        return "non-finite output"
    err, scale = float((a - b).abs().max()), max(float(b.abs().max()), 1e-6)
    return None if err <= tol * scale else f"max error {err:.3g} > {tol} x {scale:.3g}"
