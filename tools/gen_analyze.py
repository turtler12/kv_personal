#!/usr/bin/env python3
"""Generation benchmarks, reasoning off (instructions/1014_code_summ.md): per-item SCORES (continuous key-fact recall for
QMSum, pass/fail for DevEval) per arm, with the same cluster bootstrap as the 1013 analyses (tools/reason_ci.compare:
paired differences, gap closed, method vs method, task vs generic; clusters = meta["document"]: meetings / repos).

Scorer plug-in = the benchmark's own module ``kvt.gen_<bench>`` (the interface tools/generic_screen.py uses too):
``arm_scores(first: Path, retry: Path | None, ids: list[str] | None) -> {item id: row}`` -- first pass + out-of-budget
retry merged with ``kvt.reason.merge_retry``, each item's score looked up by id + sha256 of its generated text; a row
carries ``score`` (float in [0, 1]) or ``pass`` (bool); an unscored item (or a missing judgment) raises KeyError.
Extra numeric per-item fields named in ``GenBench.extras`` (QMSum: rougeL, words) are averaged per arm.

An arm enters the comparison only when EVERY eval item is generated and scored (else "pending", with the reason).

    python tools/gen_analyze.py qmsum --pair 1.7B-8B [--cfgs cfgs.json] [--json out.json]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reason_ci as RC  # noqa: E402


@dataclass(frozen=True)
class GenBench:
    metric: str                     # what the per-item score is
    extras: tuple[str, ...] = ()    # extra numeric per-item fields averaged per arm
    unusable: tuple[str, ...] = ()  # (field, value) markers of unusable output: row[field] in these values


GEN: dict[str, GenBench] = {
    "qmsum": GenBench(metric="key-fact recall", extras=("rougeL", "words")),
    "deveval": GenBench(metric="pass@1"),
    "math500": GenBench(metric="accuracy (math_verify)"),   # 1015 builder 2 (kvt/gen_math500.py)
    "bcb": GenBench(metric="pass@1"),                       # 1015 builder 2 (kvt/gen_bcb.py)
    "deveval_think": GenBench(metric="pass@1"),             # 1017: same items, thinking on (kvt/gen_deveval_think.py)
    "bcb_think": GenBench(metric="pass@1"),                 # 1017: same items, thinking on (kvt/gen_bcb_think.py)
    "qmsum_think": GenBench(metric="key-fact recall", extras=("rougeL", "words")),  # 1018 GLM-5: thinking on
    "math500_think": GenBench(metric="accuracy (math_verify)"),                    # 1018 GLM-5: thinking on
}
UNUSABLE = {"qmsum": ("zero_reason", ("empty",)), "deveval": ("kind", ("no_block", "unparseable", "empty_body")),
            "math500": ("kind", ("no_boxed",)), "bcb": ("kind", ("no_code",))}
UNUSABLE.update({"deveval_think": UNUSABLE["deveval"], "bcb_think": UNUSABLE["bcb"], "qmsum_think": UNUSABLE["qmsum"],
                 "math500_think": UNUSABLE["math500"]})
HEALTH_UNUSABLE = 0.30   # 1014 §4: looped + unusable output above this -> stop extending the arm, report it
HEALTH_B_OOB = 0.10      # report B's out-of-budget rate above this


def first_max_new(bench: str) -> int:
    """The first-pass budget = the bench's registered max_new (the value of --retry-oob-from)."""
    return RC.load_bench(bench).max_new


def score_of(row: dict) -> float:
    return float(row["score"]) if row.get("score") is not None else float(bool(row["pass"]))


def scorer(bench: str) -> Any:
    return importlib.import_module(f"kvt.gen_{bench}").arm_scores


def arm_scores(bench: str, pair: str, *, seed: int = 0, ids: list[str] | None = None
               ) -> dict[str, dict[str, dict] | str]:
    """{arm: {item id: merged row with "score"}} for every arm of the pair found (reason_ci.discover labels: A / B / Bq
    natives, ``A->B@<cfg>`` transfer arms, ``A@lora:<name>`` A + LoRA (task) arms); an arm whose items are not all scored maps to the KeyError message."""
    fn = scorer(bench)
    out: dict[str, Any] = {}
    for arm, f in RC.discover(bench, pair, first_max_new=first_max_new(bench), seed=seed).items():
        try:
            rows = fn(f.first, f.retry, ids=ids)
            out[arm] = {i: {**r, "score": score_of(r)} for i, r in rows.items()}
        except KeyError as e:
            out[arm] = str(e.args[0] if e.args else e)
    return out


def scores(bench: str, pair: str, **kw: Any) -> dict[str, dict[str, float]]:
    """bench -> {arm: {item id: score}} (fully scored arms only)."""
    return {arm: {i: r["score"] for i, r in rows.items()} for arm, rows in arm_scores(bench, pair, **kw).items()
            if isinstance(rows, dict)}


def analyze_gen(bench: str, pair: str, maps: list[RC.MapSpec] | None = None, *, n_boot: int = RC.N_BOOT,
                boot_seed: int = RC.BOOT_SEED, seed: int = 0, natives: tuple[str, ...] = ("A", "B", "Bq"),
                examples: int | None = None) -> dict:
    """The result dict of reason_ci.analyze_think (regime "gen") on the per-item scores: every eval item is paired
    (all rows are generated); ``acc`` holds the mean SCORE (recall / pass@1) with its clustered CI. ``examples`` N:
    only the first N items of the fixed order (an arm lacking any of them is pending)."""
    a_model, b_model = RC.split_pair(pair)
    spec = GEN.get(bench)
    out: dict[str, Any] = {"bench": bench, "pair": f"{a_model}-{b_model}", "regime": "gen", "status": "ok",
                           "noun": RC.cluster_noun(bench), "metric": spec.metric if spec else None, "rows": [],
                           "pending": [], "notes": [], "n_boot": n_boot, "boot_seed": boot_seed}
    if spec is None:
        out["status"] = f"pending ({bench} is not a generation benchmark)"
        return out
    try:
        b = RC.load_bench(bench)
        items = b.load()
        fn = scorer(bench)
        found = RC.discover(bench, pair, first_max_new=b.max_new, seed=seed)
    except (KeyError, FileNotFoundError, ImportError, AttributeError, RuntimeError) as e:
        out["status"] = f"pending ({type(e).__name__}: {e})"
        return out
    by_id = {it.id: it for it in items}
    ids = [it.id for it in items][:examples or None]
    out.update({"n": len(ids), "full_n": len(items), "screen": len(ids) < len(items), "first_max_new": b.max_new})
    if maps is None:
        maps = [RC.MapSpec(a[len("A->B@"):], "map", a[len("A->B@"):]) for a in sorted(found) if a.startswith("A->B@")]
    wanted = [(k, k, None) for k in natives] + [(m.label, m.arm, m) for m in maps]
    per: dict[str, dict[str, dict]] = {}
    first_only: dict[str, dict[str, float] | None] = {}
    for label, arm, m in wanted:
        f = found.get(arm)
        if f is None:
            status = "pending"
            if m is not None and m.kind == "lora":  # A + LoRA (task) whose fit selected step 0 = A: never evaluated
                rec = RC.lora_record(m.cfg[len("lora:"):])
                if rec is not None and rec.get("selected_step_0") == "A":
                    status = "selected step 0 = A (not evaluated)"
            out["pending"].append({"label": label, "arm": arm, "have": 0, "status": status})
            continue
        try:
            rows = fn(f.first, f.retry, ids=ids)
        except KeyError as e:
            msg = str(e.args[0] if e.args else e)
            out["pending"].append({"label": label, "arm": arm, "have": 0, "status": f"pending ({msg})"})
            continue
        per[arm] = {i: {**r, "score": score_of(r)} for i, r in rows.items()}
        try:  # first pass alone (its own scores; the retry file left out)
            first_only[arm] = {i: score_of(r) for i, r in fn(f.first, None, ids=ids).items()}
        except KeyError:
            first_only[arm] = None
        out["notes"] += [f"{label}: {n}" for n in f.notes]
    if not per:
        out["status"] = "pending"
        return out
    included = set(per)
    arms_in = {}
    for arm in per:
        arms_in[arm] = {"correct": {i: per[arm][i]["score"] for i in ids}}
        if first_only.get(arm) is not None:
            arms_in[arm]["first"] = first_only[arm]
    clusters = [RC.item_cluster(bench, by_id[i]) for i in ids]
    stats = RC.compare(arms_in, ids, clusters, [m for _l, _a, m in wanted if m is not None], n_boot=n_boot,
                       boot_seed=boot_seed)
    out.update({k: stats[k] for k in ("clusters", "b_minus_a", "contrasts", "task_vs_generic")})
    for label, arm, m in wanted:
        if arm not in included:
            continue
        rows = per[arm]
        first_oc = [rows[i]["first_outcome"] for i in ids]
        after_oc = [rows[i]["outcome"] for i in ids]
        row = {"label": label, "arm": arm, "method": m.method if m else None, "kind": m.kind if m else "native",
               "cfg": m.cfg if m else None, **stats["arms"][arm],
               "outcomes_first": {o: first_oc.count(o) for o in RC.OUTCOMES},
               "outcomes_after": {o: after_oc.count(o) for o in RC.OUTCOMES},
               "retry_pending": sum(1 for i in ids if rows[i]["first_outcome"] == "out_of_budget"
                                    and not rows[i]["retried"]),
               **{f"mean_{x}": (sum(float(rows[i][x]) for i in ids if rows[i].get(x) is not None)
                                / max(1, sum(1 for i in ids if rows[i].get(x) is not None))) for x in spec.extras}}
        field, bad = UNUSABLE.get(bench, ("", ()))
        row["unusable"] = sum(1 for i in ids if rows[i].get(field) in bad)
        unusable = sum(1 for i in ids if rows[i]["outcome"] == "looped" or rows[i].get(field) in bad)
        row["unusable_rate"] = unusable / len(ids)
        if row["unusable_rate"] > HEALTH_UNUSABLE:
            out["notes"].append(f"HEALTH: {label}: looped + unusable output {unusable}/{len(ids)} > 30%")
        if arm == "B":
            oob = first_oc.count("out_of_budget") / len(ids)
            if oob > HEALTH_B_OOB:
                out["notes"].append(f"B out-of-budget rate (first pass) {oob:.2f} > 0.10")
        out["rows"].append(row)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/gen_analyze.py")
    ap.add_argument("bench", choices=sorted(GEN))
    ap.add_argument("--pair", default="1.7B-8B")
    ap.add_argument("--cfgs", default=None, help="cfg JSON (tools/reason_ci.py format; keys task:qmsum / task:deveval)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    maps = RC.maps_from_cfgs(json.loads(Path(a.cfgs).read_text()), a.pair, a.bench) if a.cfgs else None
    res = analyze_gen(a.bench, a.pair, maps)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    print(f"{a.bench} {res['pair']}: {res['status']}, n={res.get('n')} items, {res.get('clusters')} {res['noun']} "
          f"({res.get('metric')})")
    for r in res["rows"]:
        acc = RC.Stat(**{k: r["acc"][k] for k in ("est", "lo", "hi", "n", "clusters")})
        extra = " ".join(f"{k}={r[k]:.3f}" for k in r if k.startswith("mean_"))
        print(f"  {r['label']:28s} {acc.fmt(signed=False)}  {extra}  outcomes {r['outcomes_after']}")
    for p in res["pending"]:
        print(f"  {p['label']:28s} {p['status']}")
    for n in res["notes"]:
        print(f"  note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
