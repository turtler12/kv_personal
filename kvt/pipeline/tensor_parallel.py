"""Tensor-parallel steps (``docs/TP.md``): ``torchrun`` launch of a step's ranks and joining the group inside them."""

from __future__ import annotations

import sys
from collections.abc import Sequence


def torchrun_argv(argv: Sequence[str], nproc: int) -> list[str]:
    """``argv`` as a ``torchrun`` launch of ``nproc`` local ranks, each launch on its own free rendezvous port."""
    head = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={int(nproc)}"]
    if len(argv) > 1 and argv[0] == sys.executable:
        return [*head, *argv[1:]]
    return [*head, "--no-python", *argv]


def launched() -> bool:
    """This process is a rank of a ``torchrun`` launch (any world size)."""
    import torch.distributed as dist

    return dist.is_available() and dist.is_torchelastic_launched()


def join() -> None:
    """Join the tensor-parallel group when launched by ``torchrun`` (no-op otherwise or at world 1); ranks other
    than 0 log errors only."""
    if launched():
        import logging

        from kvt import paths
        from kvt.dist import tp

        tp.init_from_env()
        if tp.active:
            tp.lockstep_enabled = paths.tp_lockstep()
            if not tp.is_main:
                logging.getLogger("kvt").setLevel(logging.ERROR)
