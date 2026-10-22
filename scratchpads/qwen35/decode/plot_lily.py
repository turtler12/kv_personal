"""Step 2 of the Qwen3.5 pair plot: draw plot_export.py's JSON with lily's kvt.analysis.plot exactly as lily's
build_table + render draw a pair plot (final_plots/qwen3-1.7b_qwen3-4b.png): its Bar / Group / Table / _footer /
_inputs_sha / _arrange / render, colours (RECEIVER_HUES, MAP_TINTS), title / subtitle / rule box. Run with a lily
checkout first on PYTHONPATH (lily's eval registry gives labels, datasets, sections, output lengths):

    PYTHONPATH=<lily checkout> python plot_lily.py <export.json> <out.png>
"""
import json
import sys
from pathlib import Path

from kvt.analysis import plot as P
from kvt.analysis.stats import Stat
from kvt.config import load

LILY_ID = {"arc": "arc@off", "math500": "math500@off", "zebralogic": "zebralogic@on", "quality_off": "quality@off",
           "longbench2_off": "longbench2@off", "deveval": "deveval@off"}
NAMES = {"qwen3.5-0.8b": "Qwen3.5-0.8B", "qwen3.5-4b": "Qwen3.5-4B"}


def stat(d):
    return None if d is None else Stat(n=d["n"], mean=d["mean"], lo=d["lo"], hi=d["hi"], items_sha=d["items_sha"],
                                       clusters=d["clusters"])


def main() -> None:
    src_json, out = sys.argv[1], Path(sys.argv[2])
    ex = json.load(open(src_json))
    reg, rules = load.load_evals(), load.load_globals()
    src, rcv = NAMES[ex["source"]], NAMES[ex["receiver"]]
    hue = P.RECEIVER_HUES[0]
    look = {"native:source": ("source", f"{src} native", "white", "black"),
            f"map:{ex['map']}": ("map", f"{src}→{rcv} map ({ex['map']})", P._tint(hue, P.MAP_TINTS[0]), hue),
            "native:receiver": ("receiver", f"{rcv} native", hue, hue),
            "qonly:receiver": ("qonly", f"{rcv} without context", "none", P.QONLY_COLOR)}
    groups = []
    for e in ex["evals"]:
        ids = [i for i in reg.evals if i == LILY_ID[e["eval"]]]
        if not ids:
            raise SystemExit(f"lily has no eval {LILY_ID[e['eval']]} (have {sorted(reg.evals)[:40]})")
        spec = reg.evals[ids[0]]
        assert spec.thinking == e["thinking"], (spec.id, spec.thinking, e["thinking"])
        bars, qonly = [], []
        for b in e["bars"]:
            role, label, face, edge = look[b["arm"]]
            k, N = b["have"], b["want"]
            bar = P.Bar(arm=b["arm"], pair=ex["pair"], role=role, label=label, face=face, edge=edge, hatch="",
                        stat=stat(b["stat"]), status="ok" if k and k == N else "partial" if k else "pending",
                        env={kk: tuple(v) for kk, v in b["env"].items()}, have=k, want=N,
                        result_key=b["result_key"], retry_pending=b["retry_pending"])
            (qonly if role == "qonly" else bars).append(bar)
        metric = P.METRICS.get(e["scorer"] or "")
        N, G = e["N"], e["clusters"]
        detail = f"{N} items, {G} {P.NOUNS.get(e['bench'], 'documents')}" if metric else f"{N} questions"
        detail += f" (screen of {spec.n})" if N < spec.n else ""
        detail += f"\n{metric}" if metric else ""
        groups.append(P.Group(eval_id=spec.id, label=spec.label, detail=detail, dataset=spec.dataset,
                              section=P.SECTIONS[spec.input], reasoning=spec.thinking, output=spec.output_len,
                              n=spec.n, N=N, clusters=G, chance=e["chance"], bars=tuple(bars), qonly=tuple(qonly),
                              scorer=e["score_file"], harness_lock=e["harness_lock"], note=""))
    groups, omitted = P._arrange(groups)
    footer, warns = P._footer(groups, omitted)
    title = f"KV-cache transfer, accuracy per benchmark: {src} → {rcv} — screen (each eval's first {ex['n']} items)"
    sub = (f"{src}→{rcv}: {ex['map']} = KVLingo, preset kvlingo + stage1.nu=2; trained <= 9216 tokens",
           "every 4B cache slot mapped (attention K/V + Gated DeltaNet conv state + S): the 4B never prefills")
    rule = "\n".join(["white = source native, solid = receiver native, light = map (one hue per receiver)", P.BG_RULE])
    table = P.Table(plot=out.stem, phase="screen", title=title, subtitle=sub, groups=tuple(groups),
                    footer=tuple(footer), warnings=tuple(warns), rule_box=rule, inputs_sha=P._inputs_sha(groups),
                    stats=rules.plot, omitted=tuple(g.eval_id for g in omitted))
    print("PLOT", P.render(table, out))


if __name__ == "__main__":
    main()
