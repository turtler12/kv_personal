"""Freeze an exact-prompt transfer that lets Small rebuild its local window natively."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_pilot import _job, bind_root, check_plan, freeze_plan
from kvt_vllm.inkling_worker import _require


def window_plan(plan, window=1024, fraction=0.75, per_eval=8):
    check_plan(plan)
    _require(plan["kind"] == "quality" and window >= 0 and 0 < fraction < 1 and per_eval > 0, "invalid repair policy")
    jobs = []
    counts = {}
    for job in plan["items"]:
        uid = job["uid"]
        old = job["boundary"]
        task = old["eval_id"]
        if counts.get(task, 0) >= per_eval:
            continue
        length = old["mapped_context_tokens"]
        n = min(window, int(length * fraction))
        _require(0 <= n < length, "repair must leave genuinely mapped document tokens")
        new = dict(old, mapped_context_tokens=length - n, native_suffix_tokens=old["native_suffix_tokens"] + n)
        row = _job(uid, new, job["generation"], item_id=job["item_id"], messages=job["messages"])
        row["repair"] = {
            "window": window,
            "native_recomputed_original_tokens": n,
            "source_prefix_tokens": row["prefix_length"],
            "input_ids_unchanged": True,
            "native_recomputed_document_fraction": n / length,
        }
        jobs.append(row)
        counts[task] = counts.get(task, 0) + 1
    return freeze_plan(
        dict(
            kind="quality",
            quality=plan["quality"],
            items=jobs,
            source_plan_sha256=plan["plan_sha256"],
            repair_policy=dict(window=window, maximum_fraction=fraction),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument(
        "--window", type=int, default=1024, help="Maximum document-tail tokens for Small; 0 maps the whole document"
    )
    p.add_argument("--fraction", type=float, default=0.75)
    p.add_argument("--per-eval", type=int, default=8)
    a = p.parse_args()
    bind_root(a.directory, window_plan(json.loads(a.plan.read_text()), a.window, a.fraction, a.per_eval))
