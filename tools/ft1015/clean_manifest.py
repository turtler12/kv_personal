#!/usr/bin/env python3
"""Every DevEval result file the 1015 report / tables / plot read (for the ONE clean v2-clean scoring pass): first pass +
retry files of
  (a) every arm of the report spec(s) at its seeds (bench deveval),
  (b) the plot's DevEval group at seed 0: natives A / B / Bq, every map of the plot cfg, the FT arms, the 4B native,
  (c) the 8B samples on deveval_task_{train,val} (seeds 1-4) and the D2 in-sample arms on deveval_task_train (seed 1),
  (d) the CV benches deveval_cv0..3: every A@sft:dv_* arm and native A at the CV seeds,
  (e) extra arms (--extra 'bench|pair|arm|seed,seed').
Prints one path per line (--out file) and, to stderr, the row count = completions to score.

    python tools/ft1015/clean_manifest.py --spec tools/ft1015/spec_deveval_eval.json --plot-cfg cfg.json --out files.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import reason_ci as RC  # noqa: E402


def files_of(bench: str, pair: str, arms: list[str] | None, seeds: list[int], prefix: str | None = None) -> list[Path]:
    fm = RC.load_bench(bench).max_new
    out = []
    for s in seeds:
        for arm, f in RC.discover(bench, pair, first_max_new=fm, seed=s).items():
            if (arms is not None and arm in arms) or (prefix is not None and arm.startswith(prefix)):
                out += [x for x in (f.first, f.retry) if x is not None]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", nargs="*", default=[])
    ap.add_argument("--plot-cfg", default=None)
    ap.add_argument("--d2-arms", nargs="*", default=["A", "A@sft:dv_f1_lr5e-06_s0-ep3", "A@sft:dv_fkd_lr1e-05_s0r-ep2"])
    ap.add_argument("--cv-seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pair = "1.7B-8B"
    out: list[Path] = []
    for sp in a.spec:
        spec = json.loads(Path(sp).read_text())
        for arm in spec["arms"]:
            for f in arm["fits"]:
                out += files_of(spec["bench"], f.get("pair", pair), [f["arm"]], arm.get("seeds") or spec["seeds"])
    if a.plot_cfg:
        maps = RC.maps_from_cfgs(json.loads(Path(a.plot_cfg).read_text()), pair, "deveval")
        out += files_of("deveval", pair, ["A", "B", "Bq"] + [m.arm for m in maps], [0])
        out += files_of("deveval", "4B-8B", ["A"], [0])
    for split in ("train", "val"):
        out += files_of(f"deveval_task_{split}", pair, ["B"], [1, 2, 3, 4])
    out += files_of("deveval_task_train", pair, a.d2_arms, [1])
    for f in range(4):
        out += files_of(f"deveval_cv{f}", pair, ["A"], a.cv_seeds, prefix="A@sft:dv_")
    for e in a.extra:
        bench, p, arm, seeds = e.split("|")
        out += files_of(bench, p, [arm], [int(x) for x in seeds.split(",")])
    uniq = sorted(set(map(str, out)))
    rows = sum(max(0, Path(p).read_bytes().count(b"\n") - 1) for p in uniq)
    Path(a.out).write_text("\n".join(uniq) + "\n")
    print(f"{len(uniq)} files, {rows} rows (completions incl. untestable ones)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
