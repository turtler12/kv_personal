"""Join full-budget development scores to hardware timings with matching cache receipts."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.inkling_official_inventory import read, save, sha


def quality(report, native):
    raw = Path(report["answers"])
    assert sha(raw) == report["source_sha256"] and report["membership_sha256"] == native["membership_sha256"]
    rows = [json.loads(l) for l in raw.open()]
    assert len(rows) == report["n"] == 12 and sorted(Counter(r["benchmark"] for r in rows).values()) == [4, 4, 4]
    assert all(r["generation"]["max_tokens"] == 2048 for r in rows)
    return {arm: mean(r["answers"][arm]["score"] for r in rows) for arm in ("mini", "small", "mapped")}


def collect(a):
    figs = a.figures
    dev = read(figs / "fixed-grid-development.json")
    early = dev["frozen-small17-mixed"]
    inplace = read(figs / "inplace-transfer.json")
    distilled = inplace["paired_dev12"]
    assert distilled == dev["grid-v4-distilled-trained"] and inplace["gates"]["distilled-cpu"] == [2304, 2304]
    ss, ds = [quality(x, dev["native-full"]) for x in (early, distilled)]
    assert ss["small"] == ds["small"] and ss["mini"] == ds["mini"]
    m = read(a.mapping)
    frozen = read(a.answers / "frozen-small17-mixed/published.json")
    assert sha(a.mapping) == frozen["case"]["mapping_sha256"] and frozen["paired_sha256"] == early["source_sha256"]
    g = read(a.window / "nominee-gate/proof.json")
    assert (
        g["complete"]
        and len(g["items"]) == 2
        and all(i["compared_target_tensors"] == i["all_target_tensors_equal"] == 2304 for i in g["items"])
    )
    assert len(m["items"]) == 12 and all(r["recipe"] == g["recipe"] for r in m["items"].values())
    cells = read(figs / "fixed-tail-window2-speed.json")["cells"]
    out = []
    for n in (65536, 131072):
        run = f"nominee-{n}-n3"
        receipt = read(a.window / run / "summary.json")
        assert receipt["complete"] and receipt["composite_recipe"] == g["recipe"]
        transfer = next(c for c in cells if c["run"] == run and c["arm"] == "mapped")
        candidates = [
            c
            for c in cells
            if c["arm"] == "native-floor"
            and c["prompt_tokens"] == n
            and set(c["prompt_hashes"]) == set(transfer["prompt_hashes"])
            and c["n"] == 3
        ]
        ref = min(candidates, key=lambda c: c["median_seconds"])
        out.append(
            dict(
                name="Small-assisted transfer (17 layers)",
                tokens=n,
                n=3,
                native=ref["median_seconds"],
                transfer=transfer["median_seconds"],
                quality=ss,
                source=sha(a.window / run / "summary.json"),
                checkpoint=g["recipe"]["recipe_digest"],
                control=ref["run"],
            )
        )
    for c in inplace["cells"]:
        if c["route"] == "distilled-cpu":
            assert c["cache_gate"] == [2304, 2304] and len(set(c["input_hashes"])) == c["n"]
            out.append(
                dict(
                    name="Distilled Mini with fixed compression",
                    tokens=c["tokens"],
                    n=c["n"],
                    native=c["native_s"],
                    transfer=c["transfer_s"],
                    quality=ds,
                    source=c["raw_sha256"],
                    checkpoint=inplace["weights_index_sha256"],
                    control="tuned standalone Small",
                )
            )
    for r in out:
        r["speedup"] = r["native"] / r["transfer"]
    return sorted(out, key=lambda r: (r["name"], r["tokens"]))


def write(a, rows):
    f = a.figures / "quality-speed-frontier"
    colors = {"Small-assisted transfer (17 layers)": "#195b7d", "Distilled Mini with fixed compression": "#5b8868"}
    small = rows[0]["quality"]["small"]
    fig, ax = plt.subplots(figsize=(10.4, 5.5))
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0, 1)
    ax.fill_between([3, 6.4], small - 0.02, 1, color="#e4efe8", zorder=0)
    ax.axhline(small, color="#333f46", lw=1, ls="--", alpha=0.7)
    ax.axvline(3, color="#779384", lw=1, ls=":")
    ax.text(6.3, 0.94, "Target: ≥3× and within 2 points of Small", ha="right", va="top", color="#365746", fontsize=10)
    ax.scatter([1], [small], color="#24292d", s=55, zorder=4)
    ax.annotate("Native Small", (1, small), xytext=(7, 8), textcoords="offset points")
    for name, color in colors.items():
        rr = [r for r in rows if r["name"] == name]
        y = rr[0]["quality"]["mapped"]
        for i, r in enumerate(rr):
            x = r["speedup"]
            ax.scatter([x], [y], color=color, s=63, edgecolor="white", zorder=4)
            offset = (-6, 9) if i == 0 and len(rr) == 2 else (5, -20) if i == 1 and len(rr) == 2 else (0, 9)
            ax.annotate(
                f"{r['tokens'] // 1024}K / {x:.2f}×",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=color,
            )
        ax.scatter([], [], color=color, s=45, label=name)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#e3e7e8")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(
        xlabel="End-to-end time to first token, native Small ÷ transfer", ylabel="Mean development score (12 questions)"
    )
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(f.with_suffix(".png"), dpi=160)
    plt.close(fig)
    save(
        f.with_suffix(".json"),
        dict(
            development="4 each of QuALITY, RULER and LongBench v2; greedy original 2,048-token budget",
            timing="different held timing prompts; paired original IDs within each comparison; ratio of medians; n denotes distinct prompts",
            rows=rows,
        ),
    )
    body = "".join(
        f"<tr><td>{escape(r['name'])}</td><td>{r['tokens']:,}</td><td>{r['n']}</td><td>{r['native']:.3f}s</td><td>{r['transfer']:.3f}s</td><td>{r['speedup']:.2f}×</td><td>{r['quality']['mapped']:.1%}</td></tr>"
        for r in rows
    )
    f.with_suffix(".html").write_text(
        f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling quality and speed</title><style>body{{max-width:1080px;margin:30px auto;padding:0 18px;font:16px/1.5 system-ui;color:#26363f}}h1{{font:600 35px Georgia,serif}}img{{width:100%}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:8px;text-align:right;border-bottom:1px solid #dae1e3}}td:first-child,th:first-child{{text-align:left}}section{{overflow-x:auto}}</style><h1>Inkling transfer quality and speed</h1><p>Each point uses a mapper whose live target cache matched its reference in all 2,304 tensors on two verification prompts. Quality uses the same 12 development questions for each mapper, four per benchmark. Latency uses separate exact-length prompts with a cold document cache. Native Small scored {small:.1%}.</p><img alt="Quality versus prefill speedup for two verified routes" src="quality-speed-frontier.png"><section><table><tr><th>Route</th><th>Input tokens</th><th>Latency n</th><th>Native Small</th><th>Transfer</th><th>Speedup</th><th>Dev quality</th></tr>{body}</table></section><p>The distilled route uses Mini-derived token features. The 17-layer route runs early Small layers over the source prefix. All timings include transfer preparation and the first Small token. The 256K point has one timing sample.</p><p><a href="official-hillclimb-current.html">Official benchmark results</a> · <a href="fixed-grid-development.html">All development comparisons</a> · <a href="quality-speed-frontier.json">Verified values and hashes</a></p>"""
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("figures", "mapping", "answers", "window"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    write(a, collect(a))
