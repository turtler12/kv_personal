"""Run one shard of a screen-phase eval node by hand (the DAG shards only full-phase evals).

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_eval_shard.py P eval-<id> 0 2 &
    CUDA_VISIBLE_DEVICES=1 python scripts/fixq_eval_shard.py P eval-<id> 1 2 &

Rows land in ``<result>.shard<i>.jsonl`` next to the unsharded RowLog (readers union them); score afterwards with
``kvt step score-... --pipeline P``. Experiment helper: no writer claim, no push (hot only).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path


def main() -> int:
    from kvt.config.schema import FrozenMap
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import planned
    from kvt.pipeline.steps import _rank_context, release_arm

    pipeline, key, i, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    p = planned(pipeline, None)
    node = p.node(key)
    assert node is not None and node.key.kind == "eval", key
    node.spec = replace(node.spec, args=FrozenMap({**node.spec.args, "shard": (i, n)}))
    node._body = None
    body = node.body()
    print(f"{key}: shard {i}/{n}: {len(body.wanted())} items -> {body.outputs()}", flush=True)
    try:
        node.run(_rank_context(node, p, Ledger()))
    finally:
        release_arm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
