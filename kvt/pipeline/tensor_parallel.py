"""Tensor-parallel steps (``docs/TP.md``): the layout a step is planned with, the ``torchrun`` launch of its rank
processes and the layout each rank process loads its models on.

* **Plan** (:func:`plan_layout`, ``kvt.pipeline.dag``): ``SpeedConfig.tensor_parallel`` (the pipeline's, overridden by
  the pair's) picks the layout: ``"off"`` (or a CPU run) = ``placement.pair_layout``, the layer split; ``"auto"`` = the
  layer split when the models fit one GPU (TP 1: today's path, no torchrun), else ``placement.tp_layout`` (every
  family: GQA, MoE experts, MLA, Qwen3.5; the source replicated when it fits next to the receiver shard, else (MLA
  sources: slots whole on every rank) sharded too), else (no power-of-2 degree fits the pod, e.g. a 128B receiver on 3 GPUs) the layer split again; an int = that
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

from kvt.models.placement import Gpus, Layout, LayoutError, TpDims, Work, pair_layout, step_layout, tp_dims, tp_layout

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

Degree = int | Literal["auto", "off"]


def plan_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
                degree: Degree, hf_config: Callable[[ModelSpec], PretrainedConfig] | None = None) -> Layout:
    """The layout a step is planned and launched with (module doc). The receiver's HF config (``hf_config``, default
    ``registry.hf_config``) is read only when tensor parallelism is considered (``"auto"`` on a step that does not fit
    one GPU, or an explicit degree), the source's only when it does not fit replicated next to the receiver shard
    (``Layout.source_tp``: sharded over the same ranks). Every family splits by :func:`~kvt.models.placement.tp_dims`
    (GQA heads + MoE experts, MLA heads + experts, Qwen3.5 attention + DeltaNet heads); ``"auto"`` keeps the layer
    split when no tensor-parallel degree fits. Raises :class:`~kvt.models.placement.LayoutError` when nothing fits (an
    explicit degree that does not fit is an error, never silently the layer split)."""
    if degree == "off" or gpus.mem is None:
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
    dims = tp_dims(hf_config(receiver), receiver.weights)
    src = source

    def source_dims() -> TpDims:
        assert src is not None
        return tp_dims(hf_config(src), src.weights)

    try:
        return tp_layout(source, receiver, gpus, tokens, train=train, degree=degree, dims=dims,
                         source_dims=source_dims if source is not None else None)
    except LayoutError:
        if degree != "auto":
            raise
    return pair_layout(source, receiver, gpus, tokens, train=train)   # "auto", no degree fits: the layer split


def rank_layout(source: ModelSpec | None, receiver: ModelSpec, tokens: int, *, train: Work) -> Layout:
    """The layout of a step inside its process, the ONE call every step body uses (fit, evals, perf, smoke, controls):
    ``placement.step_layout``, which in a tensor-parallel rank process (``tp`` joined, world > 1) is the
    tensor-parallel layout of the group (the receiver head-sharded, the source on this rank's device or sharded too,
    ``placement.rank_source_tp``) and else today's layer split. Control steps are planned without TP (they train the
    SOURCE, which stays whole), so they never run as rank processes."""
    return step_layout(source, receiver, tokens, train=train)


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
