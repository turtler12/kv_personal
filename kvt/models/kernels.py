"""Which fast kernel paths run on this process's GPUs, decided once per (path, device) and logged.

No fast path assumes a device name or capability: each is checked on first use by a tiny call against its reference
path and falls back cleanly when missing, raising or disagreeing. :func:`ensure_ptxas` first points Triton at a ptxas
that knows the GPU's architecture when its bundled one does not (never overriding a hand-set ``TRITON_PTXAS_PATH``).
"""

from __future__ import annotations

import functools
import importlib.util
import logging
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import torch

from kvt import paths, slow

log = logging.getLogger(__name__)

_VERDICTS: dict[tuple[str, str], str | None] = {}   # (fast path, device) -> None (works) or why it does not
_PTXAS: dict[str, str | None] = {}                    # GPU architecture -> the ptxas set for it (None: none set)
SYSTEM_CUDA_PTXAS = "/usr/local/cuda/bin/ptxas"


def arch(device: torch.device | str) -> str:
    """The architecture Triton compiles ``device``'s kernels for, as ptxas names it (``sm_90a``, ``sm_103a``)."""
    major, minor = torch.cuda.get_device_capability(torch.device(device))
    cap = 10 * major + minor
    return f"sm_{cap}{'a' if cap >= 90 else ''}"


@functools.cache
def ptxas_knows(path: str, gpu_arch: str) -> bool:
    """Whether the ptxas at ``path`` runs and lists ``gpu_arch`` among its ``--gpu-name`` values (``--help``)."""
    try:
        out = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return re.search(rf"\b{re.escape(gpu_arch)}\b", out) is not None


def ptxas_candidates() -> list[str]:
    """Existing ptxas binaries to try, in order: the ``nvidia-cuda-nvcc-cu12`` wheel's, the one on ``PATH``, the
    system CUDA toolkit's."""
    out: list[str] = []
    try:
        spec = importlib.util.find_spec("nvidia.cuda_nvcc")
    except ModuleNotFoundError:
        spec = None
    if spec is not None and spec.submodule_search_locations:
        out += [str(Path(p) / "bin" / "ptxas") for p in spec.submodule_search_locations]
    out += [p for p in (shutil.which("ptxas"), SYSTEM_CUDA_PTXAS) if p]
    return [p for p in dict.fromkeys(out) if Path(p).is_file()]


def ensure_ptxas(device: torch.device | str) -> str | None:
    """Point Triton at a ptxas that knows ``device``'s architecture, once per architecture. Returns the ptxas set, or
    None when nothing was set (non-CUDA, no Triton, env already set, bundled one suffices, or no candidate)."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    gpu_arch = arch(dev)
    if gpu_arch in _PTXAS:
        return _PTXAS[gpu_arch]
    _PTXAS[gpu_arch] = None
    if (mine := paths.triton_ptxas()) is not None:
        if not ptxas_knows(mine, gpu_arch):
            log.warning("kernels: TRITON_PTXAS_PATH=%s has no %s (kept as set): the Triton fast paths fall back", mine,
                        gpu_arch)
        return None
    try:
        import triton
    except ImportError:
        return None
    current = str(Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas")
    if ptxas_knows(current, gpu_arch):
        return None
    for cand in ptxas_candidates():
        if ptxas_knows(cand, gpu_arch):
            paths.set_triton_ptxas(cand)
            _PTXAS[gpu_arch] = cand
            log.info("kernels: Triton's ptxas %s has no %s; compiling with %s", current, gpu_arch, cand)
            return cand
    log.warning("kernels: no ptxas knows %s (Triton's %s does not; a CUDA >= 12.9 ptxas, e.g. the nvidia-cuda-nvcc-cu12 "
                "wheel, fixes it): the Triton fast paths fall back", gpu_arch, current)
    return None


def _key(name: str, device: torch.device | str) -> tuple[str, str]:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return name, str(dev)


def decide(name: str, device: torch.device | str, check: Callable[[torch.device], str | None], *,
           slow_path: bool = True) -> bool:
    """Whether fast path ``name`` runs on ``device``: ``check(device)`` (None = works, else the reason) once per
    process and device; a CUDA fallback is a ``kvt.slow`` report (raises unless allowed) unless ``slow_path`` is False
    (the caller reports).
    Inside a CUDA graph capture an undecided path counts as unavailable."""
    key = _key(name, device)
    if key not in _VERDICTS:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        dev = torch.device(key[1])
        if dev.type == "cuda":
            try:
                ensure_ptxas(dev)
            except Exception as e:  # noqa: BLE001 - a failed lookup leaves Triton's own ptxas (the check decides)
                log.warning("kernels: ptxas lookup on %s failed (%s: %s)", key[1], type(e).__name__, e)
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
        if why is not None and slow_path and dev.type == "cuda":
            slow.report(f"kernel {name}", why)
    return _VERDICTS[key] is None


def record(name: str, device: torch.device | str, why: str | None) -> None:
    """Record a verdict found in use (a failed CUDA graph capture), logged and reported like :func:`decide`'s."""
    key = _key(name, device)
    if _VERDICTS.get(key, "unset") != why:
        _VERDICTS[key] = why
        (log.info if why is None else log.warning)("kernels: %s on %s: %s", name, key[1],
                                                   "fast path" if why is None else f"FALLBACK ({why})")
        if why is not None and torch.device(key[1]).type == "cuda":
            slow.report(f"kernel {name}", why)


def failed(name: str, device: torch.device | str) -> bool:
    """Whether fast path ``name`` is known not to work on ``device`` (decided or recorded so far)."""
    return _VERDICTS.get(_key(name, device)) is not None


def report() -> dict[str, str | None]:
    """Every verdict so far: ``"<fast path> @ <device>"`` -> None (fast path) or the fallback reason."""
    return {f"{n} @ {d}": why for (n, d), why in sorted(_VERDICTS.items())}


def isolated(code: str, device: torch.device, timeout: float = 300) -> str | None:
    """Run check ``code`` (``sys.argv[1]`` = ``device``) in a fresh interpreter: None when it exits 0, else why. For
    kernels whose failure is a sticky CUDA fault that would end this process."""
    try:
        r = subprocess.run([sys.executable, "-c", code, str(device)], capture_output=True, text=True, timeout=timeout,
                           check=False)
    except subprocess.TimeoutExpired:
        return f"check timed out after {timeout:.0f} s"
    if r.returncode == 0:
        return None
    lines = [ln for ln in (r.stderr or r.stdout).splitlines() if ln.strip()]
    return f"exit {r.returncode}: {lines[-1][:200] if lines else ''}"


def close(a: torch.Tensor, b: torch.Tensor, tol: float) -> str | None:
    """None when ``a`` matches the reference ``b`` within ``tol`` of its scale (and is finite), else the error."""
    a, b = a.float(), b.float()
    if not bool(torch.isfinite(a).all()):
        return "non-finite output"
    err, scale = float((a - b).abs().max()), max(float(b.abs().max()), 1e-6)
    return None if err <= tol * scale else f"max error {err:.3g} > {tol} x {scale:.3g}"
