#!/usr/bin/env python3
"""Free-form chat check of KV-cache transfer on Chatbot Arena prompts (bench ``chat_arena``, kvt/reason_benches.py).

Generates the replies of the two natives (A, B) and every mapped arm ``A->B@<cfg>`` with :func:`kvt.reason.run`
(thinking off, sampled, seeded; resumable per-batch JSONL under ``reason/chat_arena/...``) and after EVERY batch
rewrites, from the stored JSONL only:

  <out>/chat_arena_<A>-to-<B>.csv         one row per prompt: id, prompt, one reply column per arm, <arm>_loop (1/0)
  <out>/chat_arena_<A>-to-<B>_loops.json  per arm: loop rate (+ out-of-budget / empty counts, mean reply tokens) and
                                          paired loop-rate differences map - B / map - A with 95% bootstrap CIs
                                          (tools/reason_ci.ClusterBoot, one cluster per prompt)

"Loop" = :func:`kvt.reason.is_looping` (the tail is one 4-256-token block repeated >= 3x back to back; the row was stopped
early). A cell stays empty until that arm has generated that prompt. Re-running the same command resumes where it
stopped (finished batches are never regenerated); ``--table-only`` just rebuilds the two files.

Default maps (pair 1.7B-8B): the 1013 generic maps -- ridge rc-9e9550b4a812, HeteroFold rc-aba17df13c7f, KVLingo
rc-a11b3dc31fd7 (sweeps/1013_generic_commands.md); ``--map LABEL=CFG`` replaces them.

    # one GPU, all five arms (one batch of 100 per arm)
    python tools/chat_arena.py --pair 1.7B-8B --examples 100 --batch 100 --device cuda:0
    # two GPUs: split the arms over two processes (same output files; each rebuild reads every arm's results)
    python tools/chat_arena.py --pair 1.7B-8B --examples 100 --batch 100 --arms 1.7B 8B ridge --device cuda:0
    python tools/chat_arena.py --pair 1.7B-8B --examples 100 --batch 100 --arms HeteroFold KVLingo --device cuda:1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reason_ci as RC  # noqa: E402  (tools/)

BENCH = "chat_arena"
MAX_NEW = 2048
DEFAULT_MAPS = {"1.7B-8B": {"ridge": "rc-9e9550b4a812", "HeteroFold": "rc-aba17df13c7f",
                            "KVLingo": "rc-a11b3dc31fd7"}}
LOOP_DEFINITION = ("kvt.reason.is_looping: generation stopped early because its tail is one block of 4-256 tokens "
                   "repeated >= 3 times back to back (checked every 256 tokens and at the end)")
_SPECIALS = ("<|im_end|>", "<|endoftext|>")


def arm_table(pair: str, maps: dict[str, str]) -> dict[str, str]:
    """label -> kvt.reason arm: the natives are labelled by their model, the maps by their method."""
    a, b = RC.split_pair(pair)
    return {a: "A", b: "B", **{label: f"A->B@{cfg}" for label, cfg in maps.items()}}


def read_rows(path: Path | None) -> dict[str, dict]:
    """Rows by item id from a kvt.reason result file. Tolerates a partially written last line (another process may be
    appending while this one rebuilds the table)."""
    out: dict[str, dict] = {}
    if path is None or not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" in r:
            out[r["id"]] = r
    return out


def reply(text: str) -> str:
    for s in _SPECIALS:
        text = text.replace(s, "")
    return text.strip()


def _atomic_write(path: Path, write: Any) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        write(f)
    os.replace(tmp, path)


def build_outputs(items: list[Any], pair: str, maps: dict[str, str], out_dir: Path, *, max_new: int = MAX_NEW,
                  seed: int = 0, bench: str = BENCH) -> tuple[Path, Path, dict]:
    """(Re)write the CSV + loop JSON from every arm's stored results; returns (csv path, json path, loop summary)."""
    arms = arm_table(pair, maps)
    files = RC.discover(bench, pair, first_max_new=max_new, seed=seed)
    rows = {label: read_rows(files[arm].first if arm in files else None) for label, arm in arms.items()}
    a, b = RC.split_pair(pair)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{bench}_{a}-to-{b}"
    csv_path, json_path = out_dir / f"{stem}.csv", out_dir / f"{stem}_loops.json"

    def write_csv(f: Any) -> None:
        w = csv.writer(f)
        w.writerow(["id", "prompt", "prompt_chars", "prompt_tokens", *arms, *(f"{label}_loop" for label in arms)])
        for it in items:
            got = [rows[label].get(it.id) for label in arms]
            ntok = next((r["prompt_tokens"] for r in got if r and "prompt_tokens" in r), "")  # full chat template, identical for every arm
            w.writerow([it.id, it.context, len(it.context), ntok, *(reply(r["text"]) if r else "" for r in got),
                        *(int(bool(r.get("looped"))) if r else "" for r in got)])

    _atomic_write(csv_path, write_csv)

    ids = [it.id for it in items]
    summary: dict[str, Any] = {
        "bench": bench, "pair": pair, "examples": len(items), "max_new": max_new, "seed": seed, "thinking": False,
        "loop_definition": LOOP_DEFINITION, "arms": {}, "paired_loop_rate_diff": {},
    }
    for label, arm in arms.items():
        rs = [rows[label][i] for i in ids if i in rows[label]]
        n = len(rs)
        loops = sum(bool(r.get("looped")) for r in rs)
        summary["arms"][label] = {
            "arm": arm, "cfg": maps.get(label), "n_done": n,
            "loops": loops, "loop_rate": loops / n if n else None,
            "out_of_budget": sum((not r["finished"]) and not r.get("looped") for r in rs),
            "empty": sum(bool(r["finished"]) and not reply(r["text"]) for r in rs),
            "mean_gen_tokens": float(np.mean([r["gen_tokens"] for r in rs])) if n else None,
            "result_file": str(files[arm].first) if arm in files else None,
        }
    for label in maps:  # paired over the prompts both arms have generated
        diffs = {}
        for ref in (b, a):
            both = [i for i in ids if i in rows[label] and i in rows[ref]]
            x = np.array([float(bool(rows[label][i].get("looped"))) - float(bool(rows[ref][i].get("looped")))
                          for i in both])
            diffs[f"minus_{ref}"] = RC.ClusterBoot(both).mean(x).to_dict() if both else None
        summary["paired_loop_rate_diff"][label] = diffs
    _atomic_write(json_path, lambda f: json.dump(summary, f, indent=1))
    return csv_path, json_path, summary


def parse_maps(vals: list[str] | None, pair: str) -> dict[str, str]:
    if not vals:
        if pair not in DEFAULT_MAPS:
            raise SystemExit(f"no default maps for {pair}: pass --map LABEL=CFG ...")
        return dict(DEFAULT_MAPS[pair])
    out = {}
    for v in vals:
        label, sep, cfg = v.partition("=")
        if not sep or not label or not cfg:
            raise SystemExit(f"--map wants LABEL=CFG, got {v!r}")
        out[label] = cfg
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", default=BENCH, help="chat_arena (short first turns) or arena_humanpref_8k (> 8k tokens)")
    ap.add_argument("--pair", default="1.7B-8B")
    ap.add_argument("--map", nargs="*", help="LABEL=CFG (rc-<hash> or legacy id); default: the 1013 generic maps")
    ap.add_argument("--arms", nargs="*", help="labels to GENERATE (default: all); the table always covers all")
    ap.add_argument("--examples", type=int, default=100)
    ap.add_argument("--batch", default="100", help="int, or 'auto' (kvt.reason.auto_batch)")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=None, help="default: <reason root>/chat_arena/<A>-to-<B>")
    ap.add_argument("--table-only", action="store_true", help="only rebuild the CSV + JSON from stored results")
    a = ap.parse_args(argv)

    import importlib

    importlib.import_module("kvt.reason_benches")
    from kvt import reason as R

    maps = parse_maps(a.map, a.pair)
    arms = arm_table(a.pair, maps)
    todo = a.arms or list(arms)
    unknown = [x for x in todo if x not in arms]
    if unknown:
        raise SystemExit(f"unknown arm labels {unknown}; known: {list(arms)}")
    A, B = RC.split_pair(a.pair)
    out = a.out or R._reason_root() / a.bench / f"{A}-to-{B}"
    items = R.REASON_BENCHES[a.bench].load()[: a.examples]

    def rebuild() -> None:
        c, j, s = build_outputs(items, a.pair, maps, out, max_new=a.max_new, seed=a.seed, bench=a.bench)
        rates = ", ".join(f"{k} {v['loops']}/{v['n_done']}" for k, v in s["arms"].items())
        print(f"[chat_arena] loops: {rates} -> {c}", flush=True)

    rebuild()
    if a.table_only:
        return 0
    if len(todo) > 1:
        # one subprocess per arm: every arm starts on a clean GPU (an arm's models / compiled graphs / caches never
        # overlap the next arm's)
        import subprocess

        common = ["--bench", a.bench, "--pair", a.pair, "--examples", str(a.examples), "--batch", str(a.batch), "--max-new",
                  str(a.max_new), "--seed", str(a.seed), "--device", a.device, "--out", str(out)]
        if a.map:
            common += ["--map", *a.map]
        for label in todo:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *common, "--arms", label], check=True)
        rebuild()
        return 0
    batch = a.batch if a.batch == "auto" else int(a.batch)
    R.run(a.bench, A, B, [arms[todo[0]]], examples=a.examples, batch=batch, max_new=a.max_new, seed=a.seed,
          device=a.device, show=0, on_batch=rebuild)
    rebuild()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
