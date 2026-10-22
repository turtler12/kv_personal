"""``spawn(fn, world, backend)``: run ``fn(rank, *args)`` in ``world`` fresh processes joined into one tensor-parallel
group (tests: gloo on the CPU; production steps launch through ``torchrun`` instead, see ``docs/TP.md``).

Each child joins ``kvt.dist.tp`` over a TCP rendezvous on a free local port, runs ``fn`` and leaves the group. ``fn``
must be importable by qualified name (a module-level function); its return values come back as a list in rank order
(anything ``torch.save`` writes: floats, strings, CPU tensors of any size; serialized to bytes in the child, so no
tensor travels through shared memory, and read while the children run, so a large result never blocks a child in the
pipe). A child that raises fails the whole call (``torch.multiprocessing.ProcessRaisedException`` carrying the
child's traceback).
"""

from __future__ import annotations

import io
import socket
from collections.abc import Callable
from typing import Any


def free_port() -> int:
    """An unused local TCP port (released before the rendezvous binds it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _child(rank: int, fn: Callable[..., Any], world: int, backend: str, port: int, threads: int | None, queue: Any,
           args: tuple) -> None:
    import torch

    from kvt.dist import tp

    if threads is not None:
        torch.set_num_threads(threads)
    tp.init(rank, world, backend=backend, init_method=f"tcp://127.0.0.1:{port}")
    try:
        buf = io.BytesIO()
        torch.save(fn(rank, *args), buf)
        queue.put((rank, buf.getvalue()))
    finally:
        tp.shutdown()


def spawn(fn: Callable[..., Any], world: int, backend: str = "gloo", *args: Any,
          threads: int | None = None) -> list[Any]:
    """Run ``fn(rank, *args)`` on ranks ``0..world-1`` (each in a spawned process inside the ``tp`` group of
    ``world`` ranks over ``backend``); returns the ranks' results in rank order. ``threads`` caps each child's torch
    CPU threads."""
    import torch
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    procs = mp.start_processes(_child, args=(fn, world, backend, free_port(), threads, queue, args), nprocs=world,
                               join=False, start_method="spawn")
    raw: dict[int, bytes] = {}

    def drain() -> None:
        while not queue.empty():
            rank, value = queue.get()
            raw[rank] = value

    while True:            # read results as they come (a child blocks in put until its bytes leave the pipe)
        drain()
        if procs.join(timeout=0.05):   # raises ProcessRaisedException when a child failed
            break
    drain()
    got = {r: torch.load(io.BytesIO(b), weights_only=False) for r, b in raw.items()}
    missing = sorted(set(range(world)) - set(got))
    if missing:
        raise RuntimeError(f"spawn: ranks {missing} returned nothing")
    return [got[r] for r in range(world)]
