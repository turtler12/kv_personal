"""The gated delta rule kernels of the Qwen3.5 DeltaNet layers under autograd (stage 2).

:func:`install` swaps transformers' chunk / recurrent kernels for a :class:`Dispatch`: no-grad calls run the fast fla
kernel; grad calls run it only when :func:`fast_backward` probed it correct on that device, else the float32 torch
reference. Under TP the probe is agreed over ranks in :func:`probe` only (collective, called in lockstep by :func:`warm`);
an unprobed kernel trains on the reference. Gate: ``tests/models_qwen35/test_qwen35_train.py``.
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
CONV, CONV_UPDATE = "causal_conv1d_fn", "causal_conv1d_update"
PROBE_TOL = 0.05  # rms(fast - ref) / rms(ref): well above bf16 kernel noise (~1e-2)
_MODE = ["auto"]  # "auto" | "reference" | "fast"
_FAST_BWD: dict[tuple[str, str], bool] = {}


def _layers(f: Callable[..., Any] | None) -> Iterator[Callable[..., Any]]:
    """``f`` and every function it wraps (kernels' hub module, ``functools.wraps``), outermost first."""
    while f is not None:
        yield f
        if isinstance(f, torch.nn.Module):
            f = next(c.cell_contents for c in type(f).forward.__closure__ if callable(c.cell_contents))
        else:
            f = getattr(f, "__wrapped__", None)


def reference(f: Callable[..., Any]) -> Callable[..., Any]:
    """transformers' torch reference behind a kernel-dispatched function."""
    *_, last = _layers(f)
    return last


def falls_back(f: Callable[..., Any]) -> bool:
    """Whether ``f`` is transformers' kernel wrapper running its own torch function (the kernel package is missing)."""
    for g in _layers(f):
        free = getattr(getattr(g, "__code__", None), "co_freevars", ())
        if "is_new_implementation" in free:
            return not g.__closure__[free.index("is_new_implementation")].cell_contents  # type: ignore[index]
    return False


class Dispatch:
    """The modeling module's ``name``: ``fast`` (what transformers bound) or its torch reference, per call."""

    def __init__(self, name: str, fast: Callable[..., Any]) -> None:
        self.name, self.ref = name, reference(fast)
        self.fast = self.ref if falls_back(fast) else fast

    def pick(self, tensors: list[Tensor]) -> Callable[..., Any]:
        mode = _MODE[0]
        if mode != "auto":
            return self.ref if mode == "reference" else self.fast
        if tensors and tensors[0].device.type != "cuda":
            return self.ref
        if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
            return self.fast
        return self.fast if fast_backward(self, tensors[0].device) else self.ref

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        tensors = [t for t in (*args, *kwargs.values()) if isinstance(t, Tensor)]
        return self.pick(tensors)(*args, **kwargs)


def install() -> None:
    """Install device-aware dispatch for Qwen3.5 DeltaNet and causal-convolution kernels (idempotent)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    for name in (CHUNK, RECURRENT, CONV, CONV_UPDATE):
        f = getattr(M, name)
        if not isinstance(f, Dispatch):
            setattr(M, name, Dispatch(name, f))


def report_fallbacks() -> None:
    """``kvt.slow`` reports of the DeltaNet kernels that run transformers' torch code here (fla / causal_conv1d
    missing)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    from kvt import slow

    ref = [d.name for d in (chunk(), recurrent()) if d.fast is d.ref]
    if ref:
        slow.report("DeltaNet kernels", f"fla not installed: torch reference {ref} (scripts/venv/install_deltanet.sh)")
    conv = [n for n in ("causal_conv1d_fn", "causal_conv1d_update") if falls_back(getattr(M, n, None))]
    if conv:
        slow.report("DeltaNet conv", f"causal_conv1d not installed: torch {conv} (scripts/venv/install_deltanet.sh)",
                    hot=False)


def chunk() -> Dispatch:
    """The installed chunk kernel dispatcher."""
    return _installed(CHUNK)


def recurrent() -> Dispatch:
    """The installed recurrent (one-token) kernel dispatcher."""
    return _installed(RECURRENT)


def _installed(name: str) -> Dispatch:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    install()
    return getattr(M, name)


def final_state(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                initial_state: Tensor | None = None) -> Tensor:
    """S [B, Hv, dk, dv] float32 after the sequence from ``initial_state`` (None: zeros); checkpointed on the reference
    path. Chaining runs over consecutive parts equals one run, up to float noise.
    """
    f = chunk()
    inputs = (q, k, v, g, beta) + (() if initial_state is None else (initial_state,))
    fn = f.pick(list(inputs))  # chosen once: a recompute in backward must rerun the same kernel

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


# --- probe ---
def fast_backward(d: Dispatch, device: torch.device) -> bool:
    """Whether ``d.fast`` runs forward + backward on ``device`` and matches the reference (cached). Never a collective:
    under TP a kernel :func:`probe` has not agreed on runs the reference."""
    key = (d.name, str(device))
    if key in _FAST_BWD:
        return _FAST_BWD[key]
    if d.fast is d.ref:
        _FAST_BWD[key] = True
        return True
    from kvt.dist import tp

    if tp.active:
        from kvt import slow

        if d.name == CHUNK and torch.device(device).type == "cuda":
            slow.report("DeltaNet backward", f"{d.name}: tensor parallel before gated_delta.probe: torch reference")
        return False
    return _decide(d, device, agree=False)


def probe(device: torch.device | str) -> bool:
    """Probe both kernels' backward on ``device`` now (collective under TP: every rank calls it at the same point);
    whether the chunk kernel trains fast."""
    dev = torch.device(device)
    for d in (chunk(), recurrent()):
        if (d.name, str(dev)) not in _FAST_BWD:
            _decide(d, dev, agree=True)
    return fast_backward(chunk(), dev)


def _decide(d: Dispatch, device: torch.device, *, agree: bool) -> bool:
    if d.fast is d.ref:
        ok, why = True, "no fast kernel"
    else:
        with ThreadPoolExecutor(1) as pool:
            ok, why = pool.submit(_probe, d, device).result()
    from kvt.dist import tp

    if agree and tp.active:  # every tensor-parallel rank runs the same kernel (identical loss on every rank)
        ok = bool(tp.agree_min(int(ok)))
    _FAST_BWD[(d.name, str(device))] = ok
    if d.fast is not d.ref:
        log.warning("%s on %s with grad: %s (%s)", d.name, device, "fast kernel" if ok else "torch reference", why)
        if not ok and d.name == CHUNK and torch.device(device).type == "cuda":   # fla has no recurrent backward
            from kvt import slow

            slow.report("DeltaNet backward", f"{d.name}: fla backward failed its probe ({why}): torch reference")
    return ok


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
    """rms(fast - ref) / rms(ref) of outputs and input gradients of one random forward + backward; raises what fast
    raises.
    """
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


# --- warm-up ---
L2NORM_ROWS = 2048 * 32
"""fla's in-kernel q / k L2 norm (``fla.modules.l2norm``, D <= 512) autotunes per ``NB = cdiv(rows, L2NORM_ROWS)``
(rows = B x T x heads): a new length bucket autotunes (25 configs: compile, load, benchmark) at its first call. Met
first in a backward at peak memory, the module loads fail (``Triton Error [CUDA]: out of memory``: the caching
allocator holds the device; stage-2 step 31 of qwen3.5-4b__qwen3.8-27b, 2026-10-24)."""


def warm(device: torch.device | str, *, heads: int, dk: int, dv: int, max_tokens: int,
         dtype: torch.dtype = torch.bfloat16) -> list[int]:
    """Run the fast chunk kernel forward + backward once per L2-norm length bucket up to ``max_tokens`` so autotuning
    happens now (speed only), after :func:`probe` (collective); no-op unless the chunk kernel trains fast. Returns the
    token counts run.
    """
    dev = torch.device(device)
    d = chunk()
    if dev.type != "cuda" or d.fast is d.ref or _MODE[0] == "reference" or not probe(dev):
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
