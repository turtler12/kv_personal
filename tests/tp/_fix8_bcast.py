"""GPU smoke (fixer r8): a replicated source's slots prefilled on rank r and broadcast (``_broadcast_slots``) are
bitwise the receiving rank's own prefill (single and packed), stacked alike. torchrun --nproc-per-node N."""

from __future__ import annotations

import sys

import torch


def main() -> None:
    from kvt.config.load import load_models
    from kvt.config.schema import SpeedConfig
    from kvt.dist import tp
    from kvt.maps import bridge
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.train.batching import _broadcast_slots, _stack_base

    tp.init_from_env()
    spec = load_models()[sys.argv[1]]
    src = registry.load(spec, Placement(devices=(str(tp.device()),)), speed=SpeedConfig())
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randint(1000, 30000, (n,), generator=g).tolist() for n in (3000, 1500, 777)]
    bad = 0
    for label, fn in (("single", lambda: bridge.source_slots(src, torch.tensor([seqs[0]], device=tp.device()))),
                      ("packed", lambda: bridge.packed_source_slots(src, seqs))):
        with torch.no_grad():
            own = fn()
            for root in range(tp.world):
                got = _broadcast_slots(own if tp.rank == root else None, src=root)
                for name, per in own.items():
                    for a, b in zip(per, got[name], strict=True):
                        bad += int(not torch.equal(a, b))
                    bad += int((_stack_base(per) is None) != (_stack_base(got[name]) is None))
                    bad += int(_stack_base(per) is None)   # a GQA source is stacked
        print(f"rank {tp.rank} {label}: mismatches {bad}", flush=True)
    print(f"RESULT rank {tp.rank} bad={bad}", flush=True)


if __name__ == "__main__":
    main()
