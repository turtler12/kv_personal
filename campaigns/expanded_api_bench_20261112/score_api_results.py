#!/usr/bin/env python3
"""Canonical post-scorer for expanded API runner checkpoints."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from expanded_api_bench_20261112.run_api_bench import load_task
from kvt.evals.base import ResultRow
from kvt.scoring.common import Reply
from kvt.scoring import bcb, cowtext_judge, humaneval, math500, mbpp, qmsum_judge


class PlainFormat:
    @staticmethod
    def strip_stops(text: str) -> str:
        return text

    @staticmethod
    def strip_think(text: str, *, thinking: bool) -> str:
        return text


REPLY = Reply(fmt=PlainFormat(), thinking=False, after_think=False, answer_pattern=None, boxed_fallback=False)  # type: ignore[arg-type]


def result_row(raw: dict[str, Any], item: Any) -> ResultRow:
    usage = raw.get("usage") or {}
    finish = raw.get("finish_reason")
    if finish not in ("stop", "length", "error"):
        finish = "error" if raw.get("status") == "error" else None
    return ResultRow(
        id=str(raw["item_id"]), doc=str(item.doc), arm=str(raw.get("variant") or "api"), pass_="first",
        pred=None, gold=str(item.gold), correct=None, score=None, finish=finish, looped=False,
        think_closed=False, think_tokens=0, gen_tokens=int(usage.get("completion_tokens") or 0),
        prompt_tokens=int(usage.get("prompt_tokens") or 0), context_tokens=int(usage.get("prefill_tokens") or 0),
        max_new=int(raw.get("max_tokens") or 0), text=raw.get("text"), gen_ids=None, option_nll=None,
        option_mass=None, sampler="api", served={"model": str(raw.get("model") or ""),
        "provider": str(raw.get("provider") or "")},
    )


def score_group(task: str, rows: list[ResultRow], items: dict[str, Any], args: argparse.Namespace):
    if task == "humaneval":
        return list(humaneval.score(rows, items, harness=None, reply=REPLY, timeout_s=10.0))
    if task == "mbpp":
        return list(mbpp.score(rows, items, harness=None, reply=REPLY, timeout_s=10.0))
    if task == "bcb":
        return list(bcb.score(rows, items, harness=Path(args.bcb_env), reply=REPLY,
                              workers=args.workers, chunk=max(1, args.workers), timeout_s=300))
    if task == "math500":
        return list(math500.score(rows, items, harness=Path(args.math_env), reply=REPLY,
                                  workers=args.workers, timeout_s=60))
    if task == "qmsum":
        return list(qmsum_judge.score(rows, items, harness=None, reply=REPLY, max_tokens=4096,
                                      attempts=6, sampling="provider_default"))
    if task == "cowtext":
        return list(cowtext_judge.score(rows, items, harness=None, reply=REPLY, max_tokens=256,
                                        attempts=6, sampling="provider_default"))
    return []


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tasks", default="qmsum,cowtext,humaneval,mbpp,bcb,math500")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bcb-env", default="/home/ubuntu/kvt-q38-hot/_hot/scorer_envs/bcb@v1")
    p.add_argument("--math-env", default="/home/ubuntu/kvt-hot/_hot/scorer_envs/math500@v1")
    args = p.parse_args()

    wanted = {x.strip() for x in args.tasks.split(",") if x.strip()}
    raw_rows = [json.loads(line) for line in Path(args.checkpoint).read_text().splitlines() if line.strip()]
    raw_rows = [r for r in raw_rows if r.get("type") == "result" and r.get("task") in wanted and r.get("text")]
    existing: set[tuple[str, str, str]] = set()
    out = Path(args.output)
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            existing.add((str(r["task"]), str(r["item_id"]), str(r["scorer"])))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in raw_rows:
        grouped[str(raw["task"])].append(raw)

    for task in sorted(grouped):
        _spec, loaded = load_task(task)
        items = {item.id: item for item in loaded}
        source = [raw for raw in grouped[task] if raw["item_id"] in items]
        rows = [result_row(raw, items[raw["item_id"]]) for raw in source]
        scores = score_group(task, rows, items, args)
        raw_by_id = {str(r["item_id"]): r for r in source}
        for score in scores:
            key = (task, score.id, score.scorer)
            if key in existing:
                continue
            raw = raw_by_id[score.id]
            record = {"task": task, "item_id": score.id, "variant": raw.get("variant"),
                      "model": raw.get("model"), **score.to_json()}
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
                fh.flush()
            existing.add(key)
        print(json.dumps({"task": task, "input": len(rows), "scored": len(scores)}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
