"""Join official CUDA and development CPU scores to the matching serving implementation."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.inkling_official_inventory import TASKS, read, save, sha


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
    inplace = read(figs / "inplace-transfer.json")
    distilled = inplace["paired_dev12"]
    assert distilled == dev["grid-v4-distilled-trained"] and inplace["gates"]["distilled-cpu"] == [2304, 2304]
    ds = quality(distilled, dev["native-full"])
    g = read(a.window / "nominee-gate/proof.json")
    assert (
        g["complete"]
        and len(g["items"]) == 2
        and all(i["compared_target_tensors"] == i["all_target_tensors_equal"] == 2304 for i in g["items"])
    )
    counts = Counter()
    scores = {}
    uids = set()
    with a.official.open() as stream:
        for line in stream:
            row = json.loads(line)
            dataset, uid = row["dataset"], row["uid"]
            assert dataset in TASKS and uid not in uids
            uids.add(uid)
            counts[dataset] += 1
            mapped = row["mapping_receipt"]
            assert mapped["translation"]["mapper_device"] == "cuda:0" and mapped["recipe"] == g["recipe"]
            assert row["recipe_digest"] == g["recipe"]["recipe_digest"]
            assert all(x["input_ids_sha256"] == row["original_input_ids_sha256"] for x in row["answers"].values())
            scores.setdefault(dataset, []).append({k: x["score"] for k, x in row["answers"].items()})
    assert counts and max(counts.values()) == 100
    panels = [task for task in TASKS if counts[task] == 100]
    ss = {
        role: mean(mean(row[k] for row in scores[t]) for t in panels)
        for role, k in (("mini", "small"), ("small", "big"), ("mapped", "mapped"))
    }
    ledger_sha = sha(a.official)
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
                quality_panel=f"Official results · {len(panels)} panels × 100 questions",
                quality_n=100 * len(panels),
                quality_datasets={task: TASKS[task] for task in panels},
                quality_ledger_sha256=ledger_sha,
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
                    quality_panel="Development RULER, QuALITY and LongBench v2 · 4 each",
                    quality_n=12,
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
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True)
    for ax, (name, color) in zip(axes, colors.items(), strict=True):
        rr = [r for r in rows if r["name"] == name]
        small = rr[0]["quality"]["small"]
        y = rr[0]["quality"]["mapped"]
        ax.set(xlim=(0, 6.4), ylim=(0, 1.02), xlabel="Native Small TTFT ÷ transfer TTFT")
        ax.set_title(name + "\n" + rr[0]["quality_panel"], fontsize=11, pad=12)
        ax.fill_between([3, 6.4], small - 0.02, 1.02, color="#e4efe8", zorder=0)
        ax.axhline(small, color="#333f46", lw=1, ls="--", alpha=0.7)
        ax.axvline(3, color="#779384", lw=1, ls=":")
        ax.scatter([1], [small], color="#24292d", s=44, zorder=4)
        ax.annotate(f"Native Small {small:.1%}", (1, small), xytext=(3, 8), textcoords="offset points", fontsize=9)
        for i, r in enumerate(rr):
            x = r["speedup"]
            ax.scatter([x], [y], color=color, s=62, edgecolor="white", zorder=4)
            offset = (-2, 10) if i == 0 and len(rr) == 2 else (8, -18) if i == 1 and len(rr) == 2 else (0, 9)
            ax.annotate(
                f"{r['tokens'] // 1024}K / {x:.2f}×",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=color,
            )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#e3e7e8")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean score on the labeled panel")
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
        f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling quality and speed</title><style>body{{max-width:1080px;margin:30px auto;padding:0 18px;font:16px/1.5 system-ui;color:#26363f}}h1{{font:600 35px Georgia,serif}}img{{width:100%}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:8px;text-align:right;border-bottom:1px solid #dae1e3}}td:first-child,th:first-child{{text-align:left}}section{{overflow-x:auto}}</style><h1>Inkling transfer quality and speed</h1><p>Each point uses a mapper whose live target cache matched its reference in all 2,304 tensors on two verification prompts. The left panel uses 300 official GPU-mapped answers. The right uses 12 development answers from the byte-matched CPU correction. Each route has its own native Small comparison. The shaded region marks ≥3× speed with quality within two points of that control. Latency uses separate exact-length prompts with a cold document cache.</p><img alt="Quality versus prefill speedup for two verified routes" src="quality-speed-frontier.png"><section><table><tr><th>Route</th><th>Input tokens</th><th>Latency n</th><th>Native Small</th><th>Transfer</th><th>Speedup</th><th>Panel score</th></tr>{body}</table></section><p>The distilled route uses Mini-derived token features. The 17-layer route runs early Small layers over the source prefix. Its quality is the equally weighted mean of the completed 100-question panels: {escape(", ".join(next(r["quality_datasets"].values() for r in rows if "quality_datasets" in r)))}. All timings include transfer preparation and the first Small token. The 256K point has one timing sample.</p><p><a href="official-hillclimb-current.html">Official benchmark results</a> · <a href="fixed-grid-development.html">All development comparisons</a> · <a href="quality-speed-frontier.json">Verified values and hashes</a></p>"""
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("figures", "official", "window"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    write(a, collect(a))
