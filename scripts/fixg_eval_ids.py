"""Run a screen-phase eval node by hand on a subset of its items (an ids file, e.g. a confirm set); rows land in the
node's own RowLog, so a later full ``kvt step eval-...`` decodes only the rest. Experiment helper: no writer claim.

    CUDA_VISIBLE_DEVICES=2 python scripts/fixg_eval_ids.py P eval-<id> /root/kvt/items/gsminf_confirm.txt
"""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import planned
    from kvt.pipeline.steps import _rank_context, release_arm

    pipeline, key, ids = Path(sys.argv[1]), sys.argv[2], set(Path(sys.argv[3]).read_text().split())
    p = planned(pipeline, None)
    node = p.node(key)
    assert node is not None and node.key.kind == "eval", key
    body = node.body()
    every = body.wanted

    def wanted() -> list:
        return [it for it in every() if it.id in ids]

    body.wanted = wanted   # type: ignore[method-assign]
    print(f"{key}: {len(wanted())} of {len(every())} items (ids file {len(ids)}) -> {body.outputs()}", flush=True)
    try:
        node.run(_rank_context(node, p, Ledger()))
    finally:
        release_arm()
    print(f"{key}: {len(body.todo())} wanted items left", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
