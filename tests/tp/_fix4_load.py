"""Fixer round 4: GQA streamed TP load time, sliced read (``after``, as shipped) vs the old full read + cut
(``before``: ``stream_state_dict`` without ``cut_of``, then ``ShardPlan.take``), both loaded in one process and
compared tensor by tensor (``torch.equal``). ``torchrun --nproc-per-node N _fix4_load.py <model>``. Not collected."""

from __future__ import annotations

import json
import sys
import time

import torch


def _load(model: str, old: bool) -> tuple[torch.nn.Module, float, float]:
    import kvt.models.fp8_dequant as fd
    from kvt.config.load import load_models
    from kvt.dist.shard import _take, tp_placement
    from kvt.models import gqa

    orig = fd.stream_state_dict

    def old_stream(*a, cut_of=None, **k):  # noqa: ANN002, ANN003, ANN202
        for name, t in orig(*a, **k):
            cut = None if cut_of is None else cut_of(name)
            yield name, t if cut is None else _take(t, *cut)

    fd.stream_state_dict = old_stream if old else orig
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        m, _ = gqa.load_text_model(load_models()[model], tp_placement())
        torch.cuda.synchronize()
        return m, time.perf_counter() - t0, (torch.cuda.max_memory_allocated() - base) / 2**30
    finally:
        fd.stream_state_dict = orig


def main() -> None:
    """Load ``after`` then ``before`` on every rank; print one JSON line per rank."""
    from kvt.dist import tp

    tp.init_from_env()
    torch.cuda.set_device(tp.device())
    new, t_new, pk_new = _load(sys.argv[1], old=False)
    sd = {k: v.cpu() for k, v in new.state_dict().items()}       # off the GPU: room for the second load
    del new
    torch.cuda.empty_cache()
    ref, t_old, pk_old = _load(sys.argv[1], old=True)
    rd = {k: v.cpu() for k, v in ref.state_dict().items()}
    bad = [k for k in rd if not torch.equal(sd[k], rd[k])]
    print("RESULT " + json.dumps({"rank": tp.rank, "world": tp.world, "after_s": round(t_new, 2),
                                  "before_s": round(t_old, 2), "after_peak_gib": round(pk_new, 1),
                                  "before_peak_gib": round(pk_old, 1), "n": len(rd), "bad": bad[:5]}), flush=True)


if __name__ == "__main__":
    main()
