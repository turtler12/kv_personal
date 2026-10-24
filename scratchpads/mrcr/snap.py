"""Snap oracle for MRCR (branch mrcr-investigate, 2026-10-24; brainstorm C option 1): a CPU bound for "map + copy-aware
decoding". Each arm's stored reply (prefix kept) has its body replaced by the history assistant message it best matches
(full SequenceMatcher ratio over every reply) when that ratio >= tau, else left as is; rescored with the MRCR grade.
The arm's own instance choice is kept (a wrong-instance reply snaps to the wrong message), so this bounds what exact
copying ON TOP of the arm's selection gives. Not a deployable decoder (it reads the whole history after the fact).

  python scratchpads/mrcr/snap.py --arms native:qwen3-1.7b map:sup1k_tok map:task_mrcr_tok
"""

from __future__ import annotations

import argparse
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from breakdown import rows_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--taus", default="0.5,0.7")
    a = ap.parse_args()
    from kvt.analysis.stats import ClusterBoot
    from kvt.pipeline.runner import planned
    from kvt.scoring.mrcr import grade

    p = planned(Path(a.pipeline), None)
    ref = p.node(f"eval-{a.pair}/map:sup1k_tok/mrcr@off/screen").body()
    items = {it.id: it for it in ref.wanted()}
    taus = [float(x) for x in a.taus.split(",")]
    vals: dict[str, dict[str, float]] = {}
    for arm in a.arms:
        kind, name = arm.split(":", 1)
        key = (f"native-{name}/hf/native/mrcr@off/eval/screen" if kind == "native"
               else f"eval-{a.pair}/map:{name}/mrcr@off/screen")
        rows = rows_of(p.node(key).body().base())
        for tau in [None, *taus]:
            out = {}
            for iid, it in items.items():
                text = (rows[iid].get("text") or "").replace("<|im_end|>", "").lstrip()
                pre = it.meta["prefix"]
                if tau is not None and text.startswith(pre):
                    body = text[len(pre):].strip()
                    best = max(((SequenceMatcher(None, body[:3000], m.content[:3000]).ratio(), m.content)
                                for m in it.history if m.role == "assistant"), key=lambda x: x[0])
                    if best[0] >= tau:
                        text = pre + best[1]
                out[iid] = grade(text, it.gold, pre)
            vals[f"{arm} snap{'' if tau is None else tau}"] = out
    ids = list(items)
    boot = ClusterBoot(ids, {i: items[i].doc for i in ids}, n_boot=10000, seed=0)
    src = vals.get(f"native:qwen3-1.7b snap")
    for k, v in vals.items():
        m = boot.mean_ci(v)
        line = f"{k:34s} {m.mean:.3f} [{m.lo:.3f},{m.hi:.3f}]"
        if src is not None and not k.startswith("native:qwen3-1.7b"):
            d = boot.diff_ci(v, src)
            line += f"   vs 1.7B native {d.mean:+.3f} [{d.lo:+.3f},{d.hi:+.3f}]{'*' if d.sig else ''}"
        print(line)


if __name__ == "__main__":
    main()
