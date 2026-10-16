"""1015 round 2 accuracy table: every available arm on a bench, accuracy with outcome counts, and paired differences
(95% bootstrap over puzzles / repositories / meetings) against the reference arms.

    python tools/why_long_round2.py --bench zebralogic      # on the pod; prints markdown, writes /root/why_long/round2_<bench>.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from why_long_output import OUT, arm_rows, eval_rows  # noqa: E402
from why_long_summary import _weights, boot_stat, cluster_map, fmt  # noqa: E402

LOCAL = "/dev/shm/why_long_store/reason"
ARMS = {  # label -> (kind, source): "staged" = OUT/results label; "glob" = local kvt.reason result files
    "8B native": ("staged", "B"),
    "1.7B native": ("staged", "A"),
    "generic rc-3ba4 (t .6)": ("staged", "rc-3ba4e6d11ff0"),
    "task map": ("staged", "task"),
    "M3a: task stage-1 base alone": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_base-{task}-*.jsonl"),
    "rc-3ba4, temperature .3": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_rc-3ba4e6d11ff0-*.jsonl", {"temperature": 0.3}),
    "rc-3ba4, key_renorm": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_rc-3ba4e6d11ff0-*.jsonl", {"key_renorm": True}),
    "M1 r1 (own rollouts)": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_M1_r1-*.jsonl"),
    "C r1 (8B rollouts)": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_C_r1-*.jsonl"),
    "M2 r1 (reverse KL)": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_M2_r1-*.jsonl"),
    "oracle (in-sample)": ("glob", "{L}/{b}/1.7B-to-8B/A-_B@rc-363f884710b4-*.jsonl"),
}
TASK = {"zebralogic": "rc-d20f4e599ee7", "deveval": "rc-90962817986b", "qmsum": "rc-4b3e9ddea946"}
REFS = ["generic rc-3ba4 (t .6)", "1.7B native", "task map", "C r1 (8B rollouts)"]


def _filter(files: list[str], want: dict | None) -> list[str]:
    """Keep result files whose settings carry exactly the wanted diagnostic knobs (none = plain arm)."""
    out = []
    for f in files:
        with open(f) as fh:
            s = json.loads(fh.readline() or "{}").get("settings", {})
        temp = s.get("sampling", {}).get("temperature")
        kr = bool(s.get("key_renorm"))
        if want is None:
            ok = not kr and temp in (0.6, 0.7)
        else:
            ok = all((temp == v) if k == "temperature" else (kr == v) for k, v in want.items())
            if "temperature" not in want:
                ok = ok and temp in (0.6, 0.7)
        if ok:
            out.append(f)
    return out


def rows_for(bench: str, label: str, spec: tuple, items: dict) -> dict | None:
    kind, src = spec[0], spec[1]
    want = spec[2] if len(spec) > 2 else None
    if kind == "staged":
        src = TASK[bench] if src == "task" else src
        if not (OUT / "results" / bench / f"{src}.first.jsonl").exists():
            return None
        return eval_rows(bench, src, items)
    pat = src.format(L=LOCAL, R=LOCAL, b=bench, task=TASK.get(bench, "x"))
    files = [f for f in glob.glob(pat) if not f.endswith(".scores.jsonl")]
    files = _filter(files, want)
    if not files:
        return None
    tmp = Path("/dev/shm/why_long_store/_r2glob") / label.replace(" ", "_").replace("/", "_")
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("*"):
        f.unlink()
    for f in files:
        (tmp / Path(f).name).symlink_to(f)
        sc = Path(f[:-len(".jsonl")] + ".scores.jsonl")
        if sc.exists():
            (tmp / sc.name).symlink_to(sc)
    return arm_rows(bench, str(tmp / "*.jsonl"), items)


def score_of(bench: str, r: dict) -> float | None:
    if bench == "deveval":
        return float(r["pass"]) if r.get("pass") is not None else None
    if bench == "qmsum":
        return r.get("judge_score")
    return float(r["correct"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="zebralogic")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--extra", nargs="*", default=[], help="round-4 arms: kvt.reason file-arm names (A->B@file:<name>)")
    a = ap.parse_args()
    for name in a.extra:
        ARMS[name] = ("glob", "{L}/{b}/1.7B-to-8B/A-_B@file_" + name + "-*.jsonl")
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    items = {it.id: it for it in R.REASON_BENCHES[a.bench].load()[:a.n]}
    cm = cluster_map(a.bench)
    rows = {}
    for label, spec in ARMS.items():
        try:
            r = rows_for(a.bench, label, spec, items)
        except ValueError as e:
            print(f"[round2] {label}: {e}")
            r = None
        if r:
            rows[label] = r
    ids = sorted(i for i in items if all(i in r for r in rows.values()))
    W = _weights([cm[i] for i in ids])
    res = {"n": len(ids), "arms": {}}
    L = [f"| arm | accuracy (n={len(ids)}) | correct / wrong / out-of-budget / looped | mean tokens | "
         + " | ".join(f"Δ vs {x}" for x in REFS) + " |", "|---|---|---|---|" + "---|" * len(REFS)]
    vec = {k: np.array([score_of(a.bench, r[i]) or 0.0 for i in ids]) for k, r in rows.items()}
    for k, r in rows.items():
        v = vec[k]
        acc = boot_stat(lambda w, v=v: float((w * v).sum() / w.sum()), W, len(ids))
        oc = [r[i]["outcome"] for i in ids]
        cnt = "/".join(str(oc.count(o)) for o in ("correct", "wrong", "out_of_budget", "looped"))
        toks = np.mean([r[i].get("gen_tokens", 0) for i in ids])
        diffs = []
        for ref in REFS:
            if ref in vec and ref != k:
                d = boot_stat(lambda w, v=v, u=vec[ref]: float((w * (v - u)).sum() / w.sum()), W, len(ids))
                diffs.append(fmt(d))
                res["arms"].setdefault(k, {})[f"diff_{ref}"] = d
            else:
                diffs.append("–")
        res["arms"].setdefault(k, {}).update(acc=acc, outcomes=cnt, mean_tokens=float(toks))
        L.append(f"| {k} | {fmt(acc)} | {cnt} | {toks:.0f} | " + " | ".join(diffs) + " |")
    md = "\n".join(L)
    print(md)
    tag = f"_n{a.n}" if a.n != 200 or a.extra else ""
    (OUT / f"round2_{a.bench}{tag}.json").write_text(json.dumps(res, indent=1))
    (OUT / f"round2_{a.bench}{tag}.md").write_text(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
