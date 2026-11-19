"""Tensor-parallel steps (``docs/TP.md``): ``torchrun`` launch of a step's ranks and joining the group inside them."""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Sequence


def torchrun_argv(argv: Sequence[str], nproc: int) -> list[str]:
    """``argv`` as a ``torchrun`` launch of ``nproc`` local ranks, preserving child arguments verbatim."""
    head = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={int(nproc)}"]
    encoded = base64.urlsafe_b64encode(json.dumps(list(argv)).encode()).decode()
    return [*head, "-m", "kvt.pipeline._exec_argv", encoded]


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
