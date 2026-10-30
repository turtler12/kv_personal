"""Run one shard of a screen-phase eval node by hand, restricted to the item ids in a file (e.g. a confirm set).

    CUDA_VISIBLE_DEVICES=0 python scripts/fixq_eval_ids.py P eval-<id> IDS.txt 0 2 &
    CUDA_VISIBLE_DEVICES=1 python scripts/fixq_eval_ids.py P eval-<id> IDS.txt 1 2 &
    python scripts/fixq_eval_ids.py P eval-<id> IDS.txt --check     # CPU: list the kept ids + buckets, decode nothing

Every id must be among the node's wanted items (else it exits). Rows land in ``<result>.shard<i>.jsonl``; score with
``kvt step score-... --pipeline P``. Experiment helper: no writer claim, no push (hot only).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path


def main() -> int:
    from kvt.config.schema import FrozenMap
    from kvt.evals.generate import shard_items
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import planned
    from kvt.pipeline.steps import _rank_context, release_arm

    pipeline, key, ids_file = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    check = sys.argv[4:] == ["--check"]
    i, n = (0, 1) if check else (int(sys.argv[4]), int(sys.argv[5]))
    want = [x for x in ids_file.read_text().split() if x]
    p = planned(pipeline, None)
    node = p.node(key)
    assert node is not None and node.key.kind == "eval", key
    if not check:
        node.spec = replace(node.spec, args=FrozenMap({**node.spec.args, "shard": (i, n)}))
    node._body = None
    body = node.body()
    sh = body.shard, body.n_shards
    body.shard, body.n_shards = None, 1
    pool = body.wanted()   # unsharded, so the kept ids split evenly
    body.shard, body.n_shards = sh
    have = {it.id for it in pool}
    miss = [x for x in want if x not in have]
    if miss:
        raise SystemExit(f"{len(miss)} of {len(want)} ids are not wanted items of {key}, e.g. {miss[:3]}")
    keep = [it for it in pool if it.id in set(want)]
    mine = keep if n == 1 else shard_items(keep, n)[i]
    body.wanted = lambda: mine   # type: ignore[method-assign]
    print(f"{key}: {len(keep)} of {len(pool)} wanted items kept; shard {i}/{n}: {len(mine)} -> {body.outputs()}",
          flush=True)
    if check:
        print("\n".join(f"{it.id}\t{it.meta.get('bucket')}" for it in keep))
        return 0
    try:
        node.run(_rank_context(node, p, Ledger()))
    finally:
        release_arm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
