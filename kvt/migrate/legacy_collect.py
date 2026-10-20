"""OLD-side collector of the bitwise plot-table gate: runs ONE old plot command (``~/kvt_ref/tools/<tool>.py``) with
its drawing switched off and dumps every plotted number as JSON. Executed by :mod:`kvt.migrate.gate` in a SEPARATE
process of the old venv (transformers 4.57) with ``PYTHONPATH=~/kvt_ref`` and the old ``KVT_*`` roots pointing at
the hot mirror of the legacy files; it never imports the new ``kvt``.

    cd /tmp && PYTHONPATH=<kvt_ref> <old venv>/bin/python <this file> --spec spec.json --out old.json

``spec.json`` = ``{"kvt_ref", "tool": "plot_1013_p1" | a wrapper of it (``plot_1018_mistral``) | "plot_receiver_ladder"
| "receiver_sweep_table", "argv": [...]}``. Output:
``{"groups": {"<regime>/<bench>": {"n", "ids_sha", "clusters", "rows": [{"arm", "label", "est", "lo", "hi", "n",
"clusters"}]}}}``; ``ids_sha`` = sha256 (16 hex) of the canonical JSON of the paired item-id list (the new
``kvt.analysis.stats.items_sha``). Rows: the plot's own rows (``A`` / ``B`` / ``Bq`` / ``A->B@<cfg>`` /
``A@lora:<name>`` / ``A@sft:<name>``), ``extra:<model>`` (the extra native, with its own item list) and
``v2:<name>`` (generic v2 bars), ladder rows by its arm keys (``1.7B``, ``map:4B``, ``4B``, ...).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]   # never shadow old modules with ours


def items_sha(ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(ids), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()[:16]


def _row(arm: str, label: str, acc: dict) -> dict:
    return {"arm": arm, "label": label, "est": acc.get("est"), "lo": acc.get("lo"), "hi": acc.get("hi"),
            "n": acc.get("n"), "clusters": acc.get("clusters")}


def collect_p1(argv: list[str], entry: str = "plot_1013_p1") -> dict:
    """``<entry>.main(argv)`` (``plot_1013_p1`` or a wrapper that calls it, e.g. ``plot_1018_mistral``) with
    ``plot_1013_p1.collect`` / ``collect_extra_native`` / ``v2_collect`` captured."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_1013_p1 as P

    seen: dict = {}
    orig_collect, orig_v2 = P.collect, P.v2_collect

    def collect(cfgs, pair, examples, bench_n=None):  # noqa: ANN001, ANN202
        d = orig_collect(cfgs, pair, examples, bench_n)
        seen["d"], seen["pair"] = d, pair
        return d

    def v2_collect(d, cfgs, pair, a):  # noqa: ANN001, ANN202
        out = orig_v2(d, cfgs, pair, a)
        seen["v2"] = out
        return out

    def extra(d, pair, x):  # noqa: ANN001, ANN202 - old collect_extra_native, keeping each entry's item list
        import reason_ci as RC
        import sweep1013_report as R

        _a, b = RC.split_pair(pair)
        xp = f"{x}-{b}"
        seen["extra"] = {"model": x, "groups": {}}
        for _, regime, benches in P.SUPER:
            for bench in benches:
                if not d.get(f"{pair}/{regime}/{bench}"):
                    continue
                try:
                    if regime == "gen":
                        import gen_analyze as GA

                        e = GA.analyze_gen(bench, xp, [], natives=("A",))
                    elif regime == "off":
                        e = R.analyze_off(bench, xp, [], natives=("A", "B"))
                    else:
                        main = d.get(f"{pair}/{regime}/{bench}")
                        e = RC.analyze_think(bench, xp, [], examples=main.get("n") or 10**6, natives=("A",))
                except Exception as ex:  # noqa: BLE001
                    print(f"[legacy-collect] extra {bench}: {type(ex).__name__}: {ex}", flush=True)
                    continue
                r = next((rr for rr in e.get("rows", []) if rr["arm"] == "A"), None)
                if r is not None:
                    d[f"{pair}/{regime}/{bench}/extra"] = r
                    ids, _cl = P.plotted_items(bench, regime, xp, e)
                    seen["extra"]["groups"][f"{regime}/{bench}"] = {"row": r, "ids_sha": items_sha(ids),
                                                                     "n": len(ids)}

    P.collect, P.v2_collect, P.collect_extra_native = collect, v2_collect, extra
    plt.savefig = lambda *a, **k: None  # type: ignore[assignment]
    try:
        __import__(entry).main(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    d, pair = seen["d"], seen["pair"]
    groups: dict = {}
    for _, regime, benches in P.SUPER:
        for bench in benches:
            e = d.get(f"{pair}/{regime}/{bench}")
            if not e or not e.get("rows"):
                continue
            ids, clusters = P.plotted_items(bench, regime, pair, e)
            g = {"n": len(ids), "ids_sha": items_sha(ids), "clusters": len(dict.fromkeys(clusters)), "rows": []}
            for r in e["rows"]:
                g["rows"].append(_row(r["arm"], r.get("label", r["arm"]), r["acc"]))
            x = (seen.get("extra") or {}).get("groups", {}).get(f"{regime}/{bench}")
            if x is not None:
                g["rows"].append({**_row(f"extra:{seen['extra']['model']}", "extra", x["row"]["acc"]),
                                  "ids_sha": x["ids_sha"]})
            for name, mv in (seen.get("v2") or {}).items():
                vg = mv["groups"].get(f"{regime}/{bench}")
                if vg and vg.get("status") == "ok" and vg.get("acc"):
                    g["rows"].append(_row(f"v2:{name}", f"generic v2 ({name})", vg["acc"]))
            groups[f"{regime}/{bench}"] = g
    return {"groups": groups}


def collect_table(argv: list[str], ladder: bool) -> dict:
    """``plot_receiver_ladder.main`` / ``receiver_sweep_table.main`` with ``receiver_sweep_table.analyze`` captured
    (and its common item list rebuilt the way ``analyze`` builds it)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import receiver_sweep_table as T

    orig = T.analyze
    groups: dict = {}

    def analyze(regime, bench, models, maps, n=None):  # noqa: ANN001, ANN202
        out = orig(regime, bench, models, maps, n)
        order, _cl = T.bench_items(regime, bench, n if regime != "off" else None)
        got = T.collect(regime, bench, models, maps, ids=list(order) if regime == "gen" and n else None)
        arms = got["arms"]
        if order is None:
            order = sorted(set().union(*[set(v) for v in arms.values()])) if arms else []
        if regime == "off":
            nat = [arms[m] for m in models if m in arms]
            ref = set.intersection(*[set(v) for v in nat]) if nat else set()
            ids = [i for i in order if i in ref]
        else:
            ids = list(order)
        groups[f"{regime}/{bench}"] = {"n": out["n"], "ids_sha": items_sha(ids), "clusters": out.get("clusters"),
                                       "rows": [_row(k, k, v) for k, v in out["acc"].items()]}
        return out

    T.analyze = analyze
    plt.savefig = lambda *a, **k: None  # type: ignore[assignment]
    mod = __import__("plot_receiver_ladder") if ladder else T
    try:
        mod.main(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    return {"groups": groups}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    tools = Path(spec["kvt_ref"]) / "tools"
    sys.path.insert(0, str(tools))
    sys.path.insert(1, str(Path(spec["kvt_ref"])))
    tool = spec["tool"]
    if tool in ("plot_receiver_ladder", "receiver_sweep_table"):
        out = collect_table(list(spec["argv"]), ladder=tool == "plot_receiver_ladder")
    else:   # plot_1013_p1 or a wrapper around it (plot_1018_mistral)
        out = collect_p1(list(spec["argv"]), entry=tool)
    Path(a.out).write_text(json.dumps(out, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
