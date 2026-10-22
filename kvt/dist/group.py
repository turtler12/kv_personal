"""The tensor-parallel process group (:class:`TensorParallel`, the ``kvt.dist.tp`` singleton) and the Megatron
autograd functions (``copy_to`` = f, ``reduce_from`` = g, ``gather_last``); design: ``docs/TP.md``.

One process per GPU, launched by ``torchrun`` (``python -m torch.distributed.run --standalone --nproc-per-node N``):
:meth:`TensorParallel.init_from_env` joins its group (NCCL on CUDA, gloo without), rank r on ``cuda:{local rank}``.
Torch reads the torchrun environment itself (``init_method="env://"``, ``get_node_local_rank``); kvt reads only
``KVT_TP_TIMEOUT_S`` (the collective timeout, :func:`timeout`: 2 h by default, not NCCL's 10 minutes). Unlaunched
(or a one-process launch) the group stays at world 1 and every collective is the identity on its input: TP = 1 is
today's code path with no communication and no autograd node.

**NCCL inside CUDA graphs.** A rank process runs NCCL with ``NCCL_GRAPH_MIXING_SUPPORT=0`` (:data:`NCCL_ENV`, set
before the group is created unless the caller set it): NCCL then no longer inserts its per-collective serialization
nodes into captured graphs, which left the GPU idle ~54 us before every attention-side all-reduce of a decode step
(Mistral-128B TP4 decode 29.4 -> ~24.5 ms per step, same kernels, bitwise-equal tokens). In return NCCL requires
that no un-captured collective is issued while a graph launch is outstanding: the engine reports each replay
(:meth:`TensorParallel.graph_launched`) and the next eager collective first synchronizes that stream
(:func:`_settle`; a collective being captured into a graph skips it). TP = 1 has no NCCL and is untouched.

Collectives run eagerly (``torch.compiler.disable``): a compiled region (``kvt.models.fuse`` compiles whole MLP
modules) breaks its graph around them instead of tracing NCCL into Inductor. Under ``no_grad`` / inference mode the
autograd functions are skipped and the collective runs in place (no clone, no graph node).
"""

from __future__ import annotations

import datetime
import hashlib
import os
from typing import Any

import torch
from torch import Tensor

from kvt import paths

TIMEOUT_ENV = paths.ENV_TP_TIMEOUT
"""Seconds a collective may wait for the other ranks before the group fails (default :data:`TIMEOUT_S`)."""
TIMEOUT_S = 7200
"""2 h: one rank alone may resolve a checkpoint, load ~100 GB from disk or write an artifact while the others wait in
a collective; NCCL's 10-minute default would kill the group (a hung rank still fails, later)."""


NCCL_ENV = {"NCCL_GRAPH_MIXING_SUPPORT": "0"}
"""NCCL settings a rank process starts with unless its environment sets them (module doc: NCCL inside CUDA graphs)."""

_graph_stream: list[torch.cuda.Stream] = []
"""The stream of a CUDA graph replayed since the last eager collective (empty: none outstanding)."""


def timeout() -> datetime.timedelta:
    """The process group's collective timeout (:data:`TIMEOUT_ENV`, else :data:`TIMEOUT_S`)."""
    return datetime.timedelta(seconds=paths.tp_timeout_s() or TIMEOUT_S)


class LockstepError(RuntimeError):
    """Ranks disagree on a value that every rank must compute identically (:meth:`TensorParallel.lockstep`)."""


def _dist() -> Any:
    import torch.distributed as dist

    return dist


def _nccl_env() -> None:
    """Apply :data:`NCCL_ENV` before NCCL reads its parameters (the first communicator of the process)."""
    for k, v in NCCL_ENV.items():
        os.environ.setdefault(k, v)


def _settle() -> None:
    """Before an un-captured collective: wait for a CUDA graph replayed since the last one (NCCL's contract without
    graph mixing support). Nothing while a graph is being captured (that collective is part of the graph) or when no
    graph is outstanding."""
    if _graph_stream and not torch.cuda.is_current_stream_capturing():
        _graph_stream.pop().synchronize()


# ------------------------------------------------------------------------------------------------- raw collectives
@torch.compiler.disable
def _all_reduce_(t: Tensor) -> Tensor:
    _settle()
    _dist().all_reduce(t)
    return t


@torch.compiler.disable
def _all_gather(t: Tensor, dim: int, world: int) -> Tensor:
    _settle()
    t = t.contiguous()
    parts = [torch.empty_like(t) for _ in range(world)]
    _dist().all_gather(parts, t)
    return torch.cat(parts, dim=dim)


# ------------------------------------------------------------------------------------------------- autograd (f / g)
class _CopyTo(torch.autograd.Function):
    """Megatron f: forward identity, backward all-reduce (SUM) of the gradient (the input of column-parallel
    projections: every rank's partial input gradient adds up to the full one)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> Tensor:
        return _all_reduce_(grad.clone(memory_format=torch.contiguous_format))


class _ReduceFrom(torch.autograd.Function):
    """Megatron g: forward all-reduce (SUM, in place on the partial product), backward identity (the output of
    row-parallel projections)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        ctx.mark_dirty(x)
        return _all_reduce_(x)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> Tensor:
        return grad


class _GatherLast(torch.autograd.Function):
    """Forward all-gather (concat of every rank's piece on the last dim, equal pieces), backward this rank's slice."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, rank: int, world: int) -> Tensor:
        ctx.rank, ctx.width = rank, x.shape[-1]
        return _all_gather(x, -1, world)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, None, None]:
        a = ctx.rank * ctx.width
        return grad[..., a:a + ctx.width].contiguous(), None, None


# ------------------------------------------------------------------------------------------------- the group
class TensorParallel:
    """This process's place in the tensor-parallel group: ``rank`` / ``world`` / ``local_rank`` (world 1 until
    :meth:`init` / :meth:`init_from_env`), the collectives and the autograd functions. ``lockstep_enabled`` turns on
    the :meth:`lockstep` debug check (off: no communication)."""

    def __init__(self) -> None:
        self.rank = 0
        self.world = 1
        self.local_rank = 0
        self.backend: str | None = None
        self.lockstep_enabled = False

    def __repr__(self) -> str:
        return f"TensorParallel(rank {self.rank} / world {self.world}, backend {self.backend})"

    @property
    def is_main(self) -> bool:
        """Rank 0: the one rank that writes artifacts, ledger rows, heartbeats and logs."""
        return self.rank == 0

    @property
    def active(self) -> bool:
        """More than one rank."""
        return self.world > 1

    # ---------------------------------------------------------------------------------------------- lifecycle
    def init_from_env(self) -> None:
        """Join the torchrun group (no-op when not launched by torchrun, already joined, or a one-process launch).
        NCCL when CUDA is available (rank r binds ``cuda:{local rank}``), else gloo."""
        dist = _dist()
        if self.world > 1 or not dist.is_available() or not dist.is_torchelastic_launched():
            return
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        local = int(dist.get_node_local_rank(fallback_rank=0))
        if backend == "nccl":
            torch.cuda.set_device(local)
            _nccl_env()
        dist.init_process_group(backend, init_method="env://", timeout=timeout())
        if dist.get_world_size() == 1:
            dist.destroy_process_group()
            return
        self.rank, self.world, self.local_rank, self.backend = dist.get_rank(), dist.get_world_size(), local, backend

    def init(self, rank: int, world: int, *, backend: str, init_method: str, local_rank: int | None = None) -> None:
        """Join an explicit group (tests: :func:`kvt.dist.launch.spawn`); ``world`` 1 is a no-op."""
        if world == 1:
            return
        local = rank if local_rank is None else local_rank
        if backend == "nccl":
            torch.cuda.set_device(local)
            _nccl_env()
        _dist().init_process_group(backend, init_method=init_method, rank=rank, world_size=world, timeout=timeout())
        self.rank, self.world, self.local_rank, self.backend = rank, world, local, backend

    def shutdown(self) -> None:
        """Leave the group (back to world 1)."""
        dist = _dist()
        if self.world > 1 and dist.is_initialized():
            _settle()
            dist.destroy_process_group()
        self.rank, self.world, self.local_rank, self.backend = 0, 1, 0, None

    def graph_launched(self) -> None:
        """A CUDA graph holding this group's collectives was just replayed on the current stream: the next eager
        collective waits for it first (:func:`_settle`). No-op at world 1 or without NCCL."""
        if self.world > 1 and self.backend == "nccl":
            _graph_stream[:] = [torch.cuda.current_stream(self.device())]

    def device(self) -> torch.device:
        """This rank's device: ``cuda:{local rank}`` when CUDA is available, else the CPU."""
        return torch.device(f"cuda:{self.local_rank}") if torch.cuda.is_available() else torch.device("cpu")

    def _comm_device(self) -> torch.device:
        return self.device() if self.backend == "nccl" else torch.device("cpu")

    # ---------------------------------------------------------------------------------------------- collectives
    def all_reduce(self, t: Tensor) -> Tensor:
        """In-place SUM over ranks (no autograd); returns ``t``. Identity at world 1."""
        return t if self.world == 1 else _all_reduce_(t)

    def all_gather(self, t: Tensor, dim: int) -> Tensor:
        """Every rank's ``t`` (equal shapes) concatenated along ``dim`` in rank order (no autograd). ``t`` at world 1."""
        return t if self.world == 1 else _all_gather(t, dim, self.world)

    def broadcast(self, t: Tensor, src: int = 0) -> Tensor:
        """``src``'s ``t`` on every rank, in place; returns ``t``."""
        if self.world > 1:
            _settle()
            _dist().broadcast(t, src=src)
        return t

    def agree_min(self, x: int) -> int:
        """The minimum of ``x`` over ranks: every size derived from LOCAL memory (pool pages, slot counts, batch
        sizes, OOM halvings) goes through this, so every rank runs the same control flow."""
        if self.world == 1:
            return int(x)
        _settle()
        t = torch.tensor([int(x)], dtype=torch.long, device=self._comm_device())
        _dist().all_reduce(t, op=_dist().ReduceOp.MIN)
        return int(t.item())

    def agree_obj(self, obj: Any, src: int = 0) -> Any:
        """Rank ``src``'s picklable ``obj`` on every rank (rank 0's by default)."""
        if self.world == 1:
            return obj
        _settle()
        box = [obj if self.rank == src else None]
        _dist().broadcast_object_list(box, src=src, device=self._comm_device())
        return box[0]

    def lockstep(self, tag: str, value: Any) -> None:
        """Debug check (``lockstep_enabled``): raise :class:`LockstepError` on every rank when the ranks' ``value``
        (a tensor's bytes, else its ``repr``) differ at ``tag``. Off (or world 1): nothing runs."""
        if not self.lockstep_enabled or self.world == 1:
            return
        if isinstance(value, Tensor):
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            digest = hashlib.sha256(raw + str((tuple(value.shape), value.dtype)).encode()).hexdigest()
        else:
            digest = hashlib.sha256(repr(value).encode()).hexdigest()
        _settle()
        got: list[Any] = [None] * self.world
        _dist().all_gather_object(got, (tag, digest))
        if len(set(got)) > 1:
            raise LockstepError(f"ranks disagree at {tag!r}: {[d[1][:12] for d in got]}")

    # ---------------------------------------------------------------------------------------------- autograd
    def copy_to(self, x: Tensor) -> Tensor:
        """Megatron f (input of a column-parallel block): forward identity, backward all-reduce. ``x`` itself at world
        1 or without grad."""
        if self.world == 1 or not torch.is_grad_enabled():
            return x
        return _CopyTo.apply(x)

    def reduce_from(self, x: Tensor) -> Tensor:
        """Megatron g (output of a row-parallel block): forward all-reduce SUM (in place on ``x``), backward identity."""
        if self.world == 1:
            return x
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _all_reduce_(x)
        return _ReduceFrom.apply(x)

    def gather_last(self, x: Tensor) -> Tensor:
        """All-gather on the last dim (equal pieces, rank order); backward slices this rank's piece."""
        if self.world == 1:
            return x
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _all_gather(x, -1, self.world)
        return _GatherLast.apply(x, self.rank, self.world)
