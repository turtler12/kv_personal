"""Tensor-parallel steps (``docs/TP.md``): the layout a step is planned with, the ``torchrun`` launch of its rank
processes and the layout each rank process loads its models on.

* **Plan** (:func:`plan_layout`, ``kvt.pipeline.dag``): ``SpeedConfig.tensor_parallel`` (the pipeline's, overridden by
  the pair's) picks the layout: ``"off"`` (or a CPU run) = ``placement.pair_layout``, the layer split; ``"auto"`` = the
  layer split when the models fit one GPU (TP 1: today's path, no torchrun), else ``placement.tp_layout``; an int = that
  degree. ``Resources.tp`` carries the degree; it never enters a key or a node digest (speed only).
* **Launch** (:func:`torchrun_argv`, ``kvt.pipeline.runner``): a step of degree N > 1 runs as ``python -m
  torch.distributed.run --standalone --nproc-per-node N -m kvt step ...``: one rank process per GPU of the step
  (``CUDA_VISIBLE_DEVICES`` = its GPUs), the CPU threads split between them. The runner tracks the ``torchrun``
  process (its pid / pgid in the ledger); torchrun forwards SIGTERM to the ranks and tears the group down when one
  rank fails (its exit is the step's).
* **Rank processes** (:func:`rank_layout`): ``kvt step`` / ``kvt perf`` join the group (``tp.init_from_env``) before
  anything loads; inside, a step's layout is the tensor-parallel one of the group's world (the receiver head-sharded
  on ``tp.device()``, the source replicated there). Rank 0 alone writes ledger rows, heartbeats, results and logs.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

from kvt.models.placement import Gpus, Layout, LayoutError, pair_layout, step_layout, tp_dims, tp_layout

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

Degree = int | Literal["auto", "off"]


def plan_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: bool,
                degree: Degree, hf_config: Callable[[ModelSpec], PretrainedConfig] | None = None) -> Layout:
    """The layout a step is planned and launched with (module doc). The receiver's HF config (``hf_config``, default
    ``registry.hf_config``) is read only when tensor parallelism is considered: ``"auto"`` on a step that does not fit
    one GPU, or an explicit degree; a receiver without GQA KV heads (MLA) keeps the layer split. Raises
    :class:`~kvt.models.placement.LayoutError` when nothing fits."""
    if degree == "off" or gpus.mem is None or "kv_heads" not in receiver.geometry:   # no GQA heads: no TP (MLA)
        return pair_layout(source, receiver, gpus, tokens, train=train)
    if degree == "auto":
        try:
            fits_one = pair_layout(source, receiver, Gpus(1, gpus.mem), tokens, train=train).gpus == 1
        except LayoutError:
            fits_one = False
        if fits_one:
            return pair_layout(source, receiver, gpus, tokens, train=train)
    if hf_config is None:
        from kvt.models.registry import hf_config as read_config

        hf_config = read_config
    n_q, replicated = tp_dims(hf_config(receiver))
    return tp_layout(source, receiver, gpus, tokens, train=train, n_q=n_q, replicated_bytes=replicated,
                     degree=degree)


def rank_layout(source: ModelSpec | None, receiver: ModelSpec, tokens: int, *, train: bool) -> Layout:
    """The layout of a step inside its process: in a tensor-parallel rank process (``tp`` joined, world > 1) the
    tensor-parallel layout of the group (``Layout.placement``: the receiver head-sharded, the source on this rank's
    device); else ``placement.step_layout`` (today's path)."""
    from kvt.dist import tp

    if not tp.active:
        return step_layout(source, receiver, tokens, train=train)
    ids = tuple(range(tp.world))
    return Layout(tp.world, ids if source else (), ids, 1.0, f"rank {tp.rank} of {tp.world}", tp=tp.world)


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
    and at world 1)."""
    if launched():
        from kvt.dist import tp

        tp.init_from_env()
