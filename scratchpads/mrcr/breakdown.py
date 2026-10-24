"""MRCR breakdown by sub-task and outcome (branch mrcr-investigate, 2026-10-24; user: "break down MRCR tasks if
needed just like how RULER break down tasks").

For the D29 screen items of a pipeline node (``eval-<pair>/map:<map>/mrcr@off/screen``) and any arms (pipeline arms by
node key, probe tags under /root/kvt/probe/<tag>), per item:
  * sub-task fields: needles (2/4/8), length bin, ordinal asked (1st / 2nd / ...), content kind (poem, email, ...),
    gold position among the assistant replies (early / mid / late tercile), instances of the request (= needles);
  * outcome of the reply (prefix stripped): ``exact`` (score >= .99), ``right`` (best-matching history reply is the
    gold one), ``wrong_instance`` (best match = another reply to the SAME request), ``other_msg`` (best match = a reply
    to another request, ratio >= .5), ``prefix_only`` (< 20 characters after the prefix), ``no_prefix``, ``invented``.
Prints mean score and outcome counts per arm, then mean score per sub-task cell per arm, and writes JSON.

  python scratchpads/mrcr/breakdown.py --arms native:qwen3-1.7b native:qwen3-8b map:sup1k_tok probe:mrcr-K ...
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ASK = re.compile(r"Prepend (\S+) to the (\d+)\w\w \(1 indexed\) (.+?) about (.+?)\. Do not include")


def rows_of(path: Path) -> dict[str, dict]:
    out = {}
    for f in [path, *sorted(path.parent.glob(path.stem + ".shard*.jsonl"))]:
        if not f.exists():
            continue
        for line in open(f):
            r = json.loads(line)
            if r.get("pass") == "first" and "id" in r:
                out[r["id"]] = r
    return out


def scores_of(path: Path) -> dict[str, float]:
    out = {}
    for f in glob.glob(str(path.parent / (path.stem + ".scores")) + "/*.jsonl") + (
            [str(path.parents[4] / "scores.jsonl")] if "/probe/" in str(path) else []):
        for line in open(f):
            r = json.loads(line)
            if "id" in r and r.get("pass", "first") == "first":
                out[r["id"]] = float(r["score"])
    return out


def classify(text: str, item, inst: list[int], gold_i: int) -> str:
    pre = item.meta["prefix"]
    t = text.lstrip()
    if not t.startswith(pre):
        return "no_prefix"
    body = t[len(pre):].strip()
    if len(body) < 20:
        return "prefix_only"
    replies = [(i, m.content) for i, m in enumerate(item.history) if m.role == "assistant"]
    cands = sorted(replies, key=lambda x: -SequenceMatcher(None, body[:2000], x[1][:2000]).quick_ratio())[:6]
    best_i, best_r = max(((i, SequenceMatcher(None, body[:3000], c[:3000]).ratio()) for i, c in cands),
                         key=lambda x: x[1])
    if best_i == gold_i and best_r >= 0.5:
        return "right"
    if best_i in inst and best_r >= 0.5:
        return "wrong_instance"
    if best_r >= 0.5:
        return "other_msg"
    return "invented"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="configs/pipelines/mrcr-night.toml")
    ap.add_argument("--pair", default="qwen3-1.7b__qwen3-8b")
    ap.add_argument("--node-map", default="sup1k_tok")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", default="/root/kvt/logs/mrcr/breakdown.json")
    a = ap.parse_args()
    from kvt.pipeline.runner import planned

    p = planned(Path(a.pipeline), None)
    ref = p.node(f"eval-{a.pair}/map:{a.node_map}/mrcr@off/screen").body()
    items = {it.id: it for it in ref.wanted()}
    paths: dict[str, Path] = {}
    for arm in a.arms:
        kind, name = arm.split(":", 1)
        if kind == "probe":
            paths[arm] = Path(glob.glob(f"/root/kvt/probe/{name}/results/mrcr@off/mapped/*/*.jsonl")[0])
        elif kind == "native":
            paths[arm] = p.node(f"native-{name}/hf/native/mrcr@off/eval/screen").body().base()
        else:
            paths[arm] = p.node(f"eval-{a.pair}/map:{name}/mrcr@off/screen").body().base()
    meta = {}
    for iid, it in items.items():
        m = ASK.match(it.question)
        g = it.gold[len(it.meta["prefix"]):].strip()
        gi = next((i for i, x in enumerate(it.history) if x.role == "assistant" and x.content.strip() == g), -1)
        req = it.history[gi - 1].content if gi > 0 else None
        inst = [i + 1 for i, x in enumerate(it.history[:-1]) if x.role == "user" and x.content == req
                and it.history[i + 1].role == "assistant"]
        replies = [i for i, x in enumerate(it.history) if x.role == "assistant"]
        pos = replies.index(gi) / max(1, len(replies) - 1) if gi in replies else -1
        meta[iid] = {"needles": it.meta["needles"], "bin": it.meta["bin"],
                     "ordinal": m.group(2) if m else "?", "kind": m.group(3) if m else "?",
                     "gold_pos": "early" if pos < 1 / 3 else "mid" if pos < 2 / 3 else "late",
                     "n_inst": len(inst), "inst": inst, "gold_i": gi}
    res: dict[str, dict] = {}
    for arm, path in paths.items():
        rows, sc = rows_of(path), scores_of(path)
        out = {}
        for iid, it in items.items():
            if iid not in rows:
                continue
            text = rows[iid].get("text") or ""
            text = text.replace("<|im_end|>", "")
            s = sc.get(iid)
            o = "exact" if s is not None and s >= 0.99 else classify(text, it, meta[iid]["inst"], meta[iid]["gold_i"])
            out[iid] = {"score": s, "outcome": o}
        res[arm] = out
    print(f"{len(items)} items")
    print(f"{'arm':28s} {'n':>4s} {'mean':>6s}  outcomes")
    for arm, out in res.items():
        vals = [v["score"] for v in out.values() if v["score"] is not None]
        oc = Counter(v["outcome"] for v in out.values())
        print(f"{arm:28s} {len(vals):4d} {sum(vals) / max(1, len(vals)):6.3f}  " +
              " ".join(f"{k}={oc[k]}" for k in ("exact", "right", "wrong_instance", "other_msg", "prefix_only",
                                                 "no_prefix", "invented") if oc[k]))
    for field in ("needles", "bin", "ordinal", "gold_pos", "kind"):
        cells = defaultdict(list)
        for iid in items:
            cells[meta[iid][field]].append(iid)
        keys = sorted(cells, key=lambda k: (-len(cells[k]), k))[:8] if field == "kind" else sorted(cells)
        print(f"\nby {field}: " + " | ".join(f"{k} (n={len(cells[k])})" for k in keys))
        for arm, out in res.items():
            line = []
            for k in keys:
                v = [out[i]["score"] for i in cells[k] if i in out and out[i]["score"] is not None]
                line.append(f"{sum(v) / max(1, len(v)):.3f}")
            print(f"  {arm:26s} " + "  ".join(f"{x:>7s}" for x in line))
    Path(a.out).write_text(json.dumps({"meta": meta, "arms": res}, indent=0))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
