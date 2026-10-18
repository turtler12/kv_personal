#!/usr/bin/env python3
"""1017 receiver-size "ladder": ONE bar chart over the 18 evals of plots/1013_p1_accuracy.png (same groups, order,
background shading and rule-box style). Per eval, 9 bars:
    1.7B native | 1.7B->4B map | 4B native | 1.7B->8B map | 8B native | 1.7B->14B map | 14B native | 1.7B->32B map | 32B native
Every map is the 1.7B-source generic G2n8-sup1k recipe (rc-8660e1807241; the 8B one is the 1016 map file:G2n8sup1k).

Numbers come from tools/receiver_sweep_table.analyze (the plot's per-item readers; ONE common item list per eval, the
same cluster bootstrap: 10,000 resamples, seed 0) -> accuracy with its clustered 95% CI per bar. Chance lines from
tools/chance_levels.py. CPU only.

    python tools/plot_receiver_ladder.py --out plots/1017_receiver_ladder.png [--json ladder.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RECEIVERS = ("4B", "8B", "14B", "32B")
# Okabe-Ito (colour-blind safe): receiver native = solid, map into it = light tint of the same hue
COLORS = {"4B": "#0072B2", "8B": "#009E73", "14B": "#E69F00", "32B": "#CC79A7"}
MAPS = {"4B": "rc-8660e1807241", "8B": "rc-8660e1807241|file:G2n8sup1k", "14B": "rc-8660e1807241",
        "32B": "rc-8660e1807241"}


def tint(hex_color: str, f: float = 0.55) -> str:
    """Mix with white: f = share of white (same hue, lighter)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(round(c + (255 - c) * f) for c in (r, g, b)))


EXTRA = ("generation · reasoning on (code)", "gen", ("deveval_think", "bcb_think"))
EXTRA_PRETTY = {"deveval_think": "DevEval (think)", "bcb_think": "BCB (think)"}


def collect(extra: bool = False) -> list[dict]:
    import plot_1013_p1 as P
    import receiver_sweep_table as T

    maps = T._parse_maps([f"{m}={c}" for m, c in MAPS.items()])
    out = []
    for title, regime, benches in (*P.SUPER, *((EXTRA,) if extra else ())):
        for bench in benches:
            r = T.analyze(regime, bench, ["1.7B", *RECEIVERS], maps)
            r["super"] = title
            out.append(r)
            print(f"[ladder] {bench} ({regime}): n {r['n']}, arms {sorted(r['acc'])}"
                  + (f"; notes {r['notes']}" if r["notes"] else ""), flush=True)
    return out


def draw(res: list[dict], out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    import plot_1013_p1 as P
    from chance_levels import chance

    bars = [("1.7B", "1.7B native", "white", "black")]
    for m in RECEIVERS:
        bars += [(f"map:{m}", f"1.7B→{m} map", tint(COLORS[m]), COLORS[m]),
                 (m, f"{m} native", COLORS[m], COLORS[m])]
    nb, w, gap = len(bars), 0.8, 1.6
    fig, ax = plt.subplots(figsize=(34 + 3.8 * max(0, len(res) - 18), 9.5))
    x0, centers, supers = 0.0, [], []
    for r in res:
        xs = [x0 + i * w for i in range(nb)]
        centers.append(x0 + (nb - 1) * w / 2)
        for (key, _lab, face, edge), x in zip(bars, xs):
            a = r["acc"].get(key)
            if a is None:
                ax.text(x, 0.02, "pending", rotation=90, ha="center", va="bottom", fontsize=6.5, color="#888888")
                continue
            ax.bar(x, a["est"], width=w * 0.92, color=face, edgecolor=edge, linewidth=1.1, zorder=3)
            ax.errorbar(x, a["est"], yerr=[[a["est"] - a["lo"]], [a["hi"] - a["est"]]], fmt="none", ecolor="black",
                        elinewidth=0.9, capsize=2.2, zorder=4)
        ch = chance(r["bench"], r["n"])
        if ch is not None:
            ax.hlines(ch, xs[0] - w / 2, xs[-1] + w / 2, colors="#999999", linewidth=2.2, zorder=3.5)
        supers.append((r["super"], r["regime"], xs[0] - w, xs[-1] + w))
        x0 = xs[-1] + w + gap
    # background shading + super-group separators / titles (as the 1013 plot)
    groups: dict[str, list] = {}
    for title, regime, lo, hi in supers:
        g = groups.setdefault(title, [regime, lo, hi])
        g[1], g[2] = min(g[1], lo), max(g[2], hi)
    for i, (title, (regime, lo, hi)) in enumerate(groups.items()):
        ax.axvspan(lo - gap / 2 + w / 2, hi + gap / 2 - w / 2, color=P.LONG_OUT_BG if regime in ("on", "gen")
                   else P.SHORT_OUT_BG, zorder=0, linewidth=0)
        ax.text((lo + hi) / 2, 1.035, title, ha="center", va="bottom", fontsize=11.5, fontweight="bold",
                transform=ax.get_xaxis_transform())
        if i:
            ax.axvline(lo - gap / 2 + w / 2, color="#333333", linestyle="--", linewidth=1.1, zorder=1)
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{EXTRA_PRETTY.get(r['bench'], P.pretty(r['bench']))}\nn={r['n']}" for r in res], fontsize=9)
    ax.set_xlim(-w, x0 - gap)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score (accuracy / pass@1 / key-fact recall)", fontsize=11)
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.8, zorder=0)
    fig.suptitle("Receiver-size ladder: one 1.7B-source generic map per receiver (1.7B → 4B / 8B / 14B / 32B)",
                 fontsize=15, y=0.995)
    cap = ("Maps: all the 1.7B-source generic KVLingo recipe G2n8-sup1k (rc-8660e1807241; stage 2 = each receiver's own "
           "answers to the same 1,380 generic prompts, cap 1,024); no task-specific maps, no 4B-source maps. "
           "Bars = accuracy on one common item list per eval with 95% document/puzzle-clustered bootstrap CIs (as the "
           "receiver plots); grey line = chance.\n8B map + 1.7B / 8B natives are the 1016 rows (natives H100, maps H200: "
           "declared mix); 4B natives from earlier pods; 14B / 32B rows and the 4B / 14B / 32B maps on H200. 32B "
           "reasoning-off letter scores understate the 32B (it puts only 6-51% of next-token mass on the option "
           "letters; reports/1014 §1.2).")
    fig.text(0.43, 0.945, cap, ha="center", va="top", fontsize=9, color="#333333", wrap=True, linespacing=1.35)
    fig.text(0.995, 0.995, "light = 1.7B→receiver map, solid = receiver native\n"
             "green background = short output, red background = long output",
             ha="right", va="top", fontsize=12, fontweight="bold", linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#444444", linewidth=1.2))
    handles = [Patch(facecolor=face, edgecolor=edge, label=lab) for _k, lab, face, edge in bars]
    handles += [plt.Line2D([0], [0], color="#999999", linewidth=2.2, label="chance"),
                Patch(facecolor=P.SHORT_OUT_BG, edgecolor="none", label="short output (reasoning off)"),
                Patch(facecolor=P.LONG_OUT_BG, edgecolor="none", label="long output (reasoning on, code, summary)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=7, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.84, bottom=0.2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"[ladder] wrote {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plots/1017_receiver_ladder.png")
    ap.add_argument("--json", default=None, help="write the per-eval numbers (receiver_sweep_table.analyze dicts)")
    ap.add_argument("--from-json", default=None, help="draw from a saved --json instead of recomputing")
    ap.add_argument("--with-think-code", action="store_true",
                    help="append the reasoning-on code group (deveval_think, bcb_think; report §6)")
    a = ap.parse_args(argv)
    res = json.loads(Path(a.from_json).read_text()) if a.from_json else collect(a.with_think_code)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    draw(res, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
