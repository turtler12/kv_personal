"""Tensor-parallel steps (``docs/TP.md``): the ``torchrun`` launch of a step's rank processes and joining the group
inside them. The layout comes from ``kvt.models.placement.tp_layout`` (plan) / ``step_layout`` (rank process)."""

from __future__ import annotations

import sys
from collections.abc import Sequence


def torchrun_argv(argv: Sequence[str], nproc: int) -> list[str]:
    """``argv`` (``[python, -m, kvt, ...]``, or any command) as a ``torchrun`` launch of ``nproc`` local ranks (one
    rendezvous on a free local port per launch: concurrent tensor-parallel steps do not collide)."""
    head = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={int(nproc)}"]
    if len(argv) > 1 and argv[0] == sys.executable:
        return [*head, *argv[1:]]
    return [*head, "--no-python", *argv]


def launched() -> bool:
    """This process is a rank of a ``torchrun`` launch (whatever its world size)."""
    import torch.distributed as dist

    return dist.is_available() and dist.is_torchelastic_launched()


def join() -> None:
    """Join the tensor-parallel group when launched by ``torchrun`` (``kvt step`` / ``kvt perf``; a no-op otherwise
    and at world 1). In the group: the ``tp.lockstep`` debug checks follow ``$KVT_TP_LOCKSTEP``
    (``kvt.paths.tp_lockstep``), and ranks other than 0 log errors only (rank 0 alone logs, ``docs/TP.md``; every rank
    shares the step log)."""
    if launched():
        import logging

        from kvt import paths
        from kvt.dist import tp

        tp.init_from_env()
        if tp.active:
            tp.lockstep_enabled = paths.tp_lockstep()
            if not tp.is_main:
                logging.getLogger("kvt").setLevel(logging.ERROR)
