"""Tensor parallelism (``docs/TP.md``): ``tp``, the process-wide :class:`~kvt.dist.group.TensorParallel` singleton
(world 1 until :meth:`~kvt.dist.group.TensorParallel.init_from_env`), head sharding of GQA text models
(:mod:`kvt.dist.shard`) and a process launcher for tests (:mod:`kvt.dist.launch`).

TP is a speed knob only: nothing here enters a result, an answer or an artifact key, and at world 1 every collective
is the identity on its input (no communication, no autograd node), so a single-GPU model runs today's code path.

Interface (other packages import, never edit)::

    from kvt.dist import tp
    tp.init_from_env(); tp.rank, tp.world, tp.is_main; tp.device()
    tp.all_reduce(t); tp.all_gather(t, dim); tp.broadcast(t, src=0); tp.agree_min(x); tp.agree_obj(obj)
    tp.lockstep(tag, value)                        # debug: tp.lockstep_enabled = True
    tp.graph_launched()                            # after replaying a CUDA graph with collectives (group.py doc)
    tp.copy_to(x); tp.reduce_from(x); tp.gather_last(x)   # Megatron f / g / all-gather with autograd
"""

from __future__ import annotations

from kvt.dist.group import LockstepError, TensorParallel

tp = TensorParallel()

__all__ = ["LockstepError", "TensorParallel", "tp"]
