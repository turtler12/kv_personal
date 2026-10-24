"""The gated delta rule kernels of the Qwen3.5 DeltaNet layers under autograd (stage 2).

transformers binds ``torch_chunk_gated_delta_rule`` / ``torch_recurrent_gated_delta_rule`` at import to
flash-linear-attention's kernels when the package is installed (else to its torch references). Two of those cannot
take a backward everywhere: fla's chunk backward is refused on Hopper with 3.4 <= Triton < 3.7.1 (fla #640: wrong
gradients there) unless its tilelang backend runs that piece, and its fused recurrent kernel (one-token feeds) has no
backward at all. :func:`install` replaces both names in the modeling module with a dispatcher: a call that needs no
gradient runs the fast kernel; a call that does (grad mode on and an input requiring grad, the frozen prefix's S
included) runs the fast kernel when :func:`fast_backward` holds for it on that device, else transformers' torch
reference (the same math in float32; slower, more memory). The choice is made at forward time from the inputs, so a
recomputed forward (activation checkpointing) makes the same one. Under tensor parallelism (``docs/TP.md``) the kernels
see this rank's heads only, and the probe's verdict is agreed over the ranks (``tp.agree_min``: the reference unless
every rank's fast kernel passed), so every rank runs the same kernel.

:func:`fast_backward` probes once per (kernel, device), in a fresh thread (outside the caller's grad mode and saved-
tensor hooks): a small forward + backward of the fast kernel at the real head dim against the reference; a refusal,
an error or a gross mismatch (``PROBE_TOL``) selects the reference. The float-tolerance gate on the installed stack is
``tests/models_qwen35/test_qwen35_train.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

log = logging.getLogger(__name__)

CHUNK, RECURRENT = "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"
PROBE_TOL = 0.05     # rms(fast - ref) / rms(ref) per output / gradient: well above bf16 kernel noise (~1e-2)
_MODE = ["auto"]     # "auto" | "reference" | "fast" (tests: :func:`kernel`)
_FAST_BWD: dict[tuple[str, str], bool] = {}


def reference(f: Callable[..., Any]) -> Callable[..., Any]:
    """transformers' torch reference behind a kernel-dispatched function (through the hub ``Func`` module and the
    package-fallback wrapper's ``__wrapped__``)."""
    while True:
        if isinstance(f, torch.nn.Module):
            f = next(c.cell_contents for c in type(f).forward.__closure__ if callable(c.cell_contents))
        elif hasattr(f, "__wrapped__"):
            f = f.__wrapped__
        else:
            return f


class Dispatch:
    """The modeling module's ``name``: ``fast`` (what transformers bound) or its torch reference, per call."""

    def __init__(self, name: str, fast: Callable[..., Any]) -> None:
        self.name, self.fast, self.ref = name, fast, reference(fast)

    def pick(self, tensors: list[Tensor]) -> Callable[..., Any]:
        mode = _MODE[0]
        if mode != "auto":
            return self.ref if mode == "reference" else self.fast
        if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
            return self.fast
        return self.fast if fast_backward(self, tensors[0].device) else self.ref

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        tensors = [t for t in (*args, *kwargs.values()) if isinstance(t, Tensor)]
        return self.pick(tensors)(*args, **kwargs)


def install() -> None:
    """Put a :class:`Dispatch` in place of both kernels in transformers' Qwen3.5 modeling module (idempotent)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    for name in (CHUNK, RECURRENT):
        f = getattr(M, name)
        if not isinstance(f, Dispatch):
            setattr(M, name, Dispatch(name, f))


def chunk() -> Dispatch:
    """The installed chunk kernel dispatcher."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    install()
    return getattr(M, CHUNK)


def final_state(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                initial_state: Tensor | None = None) -> Tensor:
    """S [B, Hv, dk, dv] float32 after the sequence from ``initial_state`` (None: S = 0; in-kernel q / k L2 norm): the
    chunk kernel per :class:`Dispatch`. When it is the torch reference with grad, it runs under non-reentrant
    checkpointing (only its inputs are kept; its own graph, ~2.5 GB per 4B layer at 8k tokens, is rebuilt layer by layer
    in backward). The rule is a recurrence over positions, so the state after a sequence = this run over its later part
    from the state after its earlier part (up to float noise): ``Qwen35Adapter.fold`` folds a long prefix that way."""
    f = chunk()
    inputs = (q, k, v, g, beta) + (() if initial_state is None else (initial_state,))
    fn = f.pick(list(inputs))           # chosen once: a recompute in backward must rerun the same kernel

    def run(*xs: Tensor) -> Tensor:
        return fn(xs[0], xs[1], xs[2], g=xs[3], beta=xs[4], initial_state=xs[5] if len(xs) > 5 else None,
                  output_final_state=True, use_qk_l2norm_in_kernel=True)[1]

    if fn is f.ref and torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        return checkpoint(run, *inputs, use_reentrant=False)
    return run(*inputs)


@contextmanager
def kernel(mode: str) -> Iterator[None]:
    """Force ``"reference"`` or ``"fast"`` (or ``"auto"``) inside the block (tests and benchmarks)."""
    if mode not in ("auto", "reference", "fast"):
        raise ValueError(f"kernel mode {mode!r}")
    prev, _MODE[0] = _MODE[0], mode
    try:
        yield
    finally:
        _MODE[0] = prev


# ------------------------------------------------------------------------------------------------- probe
def fast_backward(d: Dispatch, device: torch.device) -> bool:
    """Whether ``d.fast`` runs forward + backward on ``device`` and matches the reference (module doc; cached)."""
    key = (d.name, str(device))
    if key not in _FAST_BWD:
        if d.fast is d.ref:
            _FAST_BWD[key] = True
        else:
            with ThreadPoolExecutor(1) as pool:
                ok, why = pool.submit(_probe, d, device).result()
            from kvt.dist import tp

            if tp.active:   # every tensor-parallel rank runs the same kernel (identical loss on every rank)
                ok = bool(tp.agree_min(int(ok)))
            _FAST_BWD[key] = ok
            log.warning("%s on %s with grad: %s (%s)", d.name, device, "fast kernel" if ok else "torch reference", why)
    return _FAST_BWD[key]


def _ratio(a: Tensor, b: Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12))


def _probe(d: Dispatch, device: torch.device) -> tuple[bool, str]:
    """(ok, reason) of :func:`compare` at 150 tokens (a partial chunk)."""
    try:
        errs = compare(d, device, 1 if d.name == RECURRENT else 150)
    except Exception as e:  # noqa: BLE001 - any refusal / failure selects the reference
        return False, f"{type(e).__name__}: {str(e)[:160]}"
    worst = max(errs, key=errs.__getitem__)
    return errs[worst] <= PROBE_TOL, f"worst rms ratio {worst} {errs[worst]:.2e}"


def compare(d: Dispatch, device: torch.device | str, tokens: int, *, heads: int = 4, dim: int = 128,
            seed: int = 0, dtype: torch.dtype = torch.bfloat16) -> dict[str, float]:
    """rms(fast - ref) / rms(ref) of the outputs (o, S) and of every input gradient of one forward + backward of
    ``d.fast`` vs ``d.ref`` on random bf16 q / k / v / beta, float32 log-decay and initial state (``tokens`` x
    ``heads`` x ``dim``), a random linear loss on o and S. Raises what the fast kernel raises."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape: int, scale: float = 1.0) -> Tensor:
        return torch.randn(*shape, generator=g) * scale

    t, h = tokens, heads
    q, k, v = (rnd(1, t, h, dim).to(dev, dtype) for _ in range(3))
    gate = (-F.softplus(rnd(1, t, h)) * 0.5).to(dev)
    beta = torch.sigmoid(rnd(1, t, h)).to(dev, dtype)
    s0 = rnd(1, h, dim, dim, scale=0.1).to(dev)
    w_o, w_s = rnd(1, t, h, dim).to(dev), rnd(1, h, dim, dim).to(dev)

    def run(f: Callable[..., Any]) -> list[Tensor]:
        xs = [x.clone().requires_grad_(True) for x in (q, k, v, gate, beta, s0)]
        with torch.enable_grad():
            o, s = f(xs[0], xs[1], xs[2], g=xs[3], beta=xs[4], initial_state=xs[5], output_final_state=True,
                     use_qk_l2norm_in_kernel=True)
            loss = (o.float() * w_o).sum() + (s.float() * w_s).sum()
            return [o.detach(), s.detach(), *torch.autograd.grad(loss, xs)]

    got = run(d.fast)
    want = run(d.ref)
    names = ("o", "S", "dq", "dk", "dv", "dg", "dbeta", "dS0")
    return {n: _ratio(a, b) for n, a, b in zip(names, got, want, strict=True)}


# ------------------------------------------------------------------------------------------------- warm-up
L2NORM_ROWS = 2048 * 32
"""fla's in-kernel q / k L2 norm (``fla.modules.l2norm``, D <= 512) autotunes per ``NB = cdiv(rows, L2NORM_ROWS)``
(rows = B x T x heads): a new length bucket autotunes (25 configs: compile, load, benchmark) at its first call. Met
first in a backward at peak memory, the module loads fail (``Triton Error [CUDA]: out of memory``: the caching
allocator holds the device; stage-2 step 31 of qwen3.5-4b__qwen3.8-27b, 2026-10-24)."""


def warm(device: torch.device | str, *, heads: int, dk: int, dv: int, max_tokens: int,
         dtype: torch.dtype = torch.bfloat16) -> list[int]:
    """Run the chunk kernel forward + backward once per fla L2-norm length bucket up to ``max_tokens`` tokens of
    ``heads`` (q / k already repeated to the value heads, as the model calls it) x ``dk`` / ``dv`` on ``device``, with
    and without an initial state, while memory is free, so every autotune and kernel load of the training run's shapes
    happens here and none at a later peak (:data:`L2NORM_ROWS`). Speed-only: Triton's autotune caches are what change;
    kernel outputs do not depend on when a config was tuned. A no-op (returns []) unless the fast kernel takes the
    gradients on ``device`` (:func:`fast_backward`: collective under tensor parallelism, so every rank calls this
    alike). Returns the token counts run."""
    dev = torch.device(device)
    d = chunk()
    if dev.type != "cuda" or d.fast is d.ref or _MODE[0] == "reference" or not fast_backward(d, dev):
        return []
    buckets = -(-max_tokens * heads // L2NORM_ROWS)
    lengths = sorted({max(1, -(-((n - 1) * L2NORM_ROWS + 1) // heads)) for n in range(1, buckets + 1)} | {max_tokens})
    g = torch.Generator(device=dev).manual_seed(0)
    for t in lengths:
        def rnd(*shape: int, dt: torch.dtype = dtype) -> Tensor:
            return torch.randn(*shape, generator=g, device=dev).to(dt).requires_grad_(True)

        for s0 in (None, rnd(1, heads, dk, dv, dt=torch.float32)):
            q, k, v = rnd(1, t, heads, dk), rnd(1, t, heads, dk), rnd(1, t, heads, dv)
            gate = (-F.softplus(torch.randn(1, t, heads, generator=g, device=dev))).requires_grad_(True)
            beta = torch.sigmoid(torch.randn(1, t, heads, generator=g, device=dev)).to(dtype).requires_grad_(True)
            with torch.enable_grad():
                o, s = d.fast(q, k, v, g=gate, beta=beta, initial_state=s0, output_final_state=True,
                              use_qk_l2norm_in_kernel=True)
                (o.float().sum() + s.float().sum()).backward()
            with torch.no_grad():
                d.fast(q, k, v, g=gate, beta=beta, initial_state=s0, output_final_state=True,
                       use_qk_l2norm_in_kernel=True)
            del q, k, v, gate, beta, o, s
    torch.cuda.synchronize(dev)
    return lengths
