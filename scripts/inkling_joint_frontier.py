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
    with raw.open() as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == report["n"] == 12 and sorted(Counter(r["benchmark"] for r in rows).values()) == [4, 4, 4]
    assert all(r["generation"]["max_tokens"] == 2048 for r in rows)
    return {arm: mean(r["answers"][arm]["score"] for r in rows) for arm in ("mini", "small", "mapped")}


def compact_quality(directory, streamed_root):
    """Verify the official ledger and the reference→streamed state bridge."""
    nomination = read(directory / "nomination.json")
    publication = read(directory / "publication-verified.json")
    paired = directory / "paired.jsonl"
    assert publication["readback_verified"] and sha(paired) == publication["paired_sha256"]
    checkpoint = nomination["weights_index_sha256"]
    policy = nomination["policy"]
    assert policy["source_mini_visits"] == 6 and policy["small_native_tail_document_tokens"] == 1024
    assert not policy["tail_capped_at_half_document"]
    equivalence = read(directory / "dev2-state-equivalence.json")
    assert equivalence["complete"] and equivalence["all_equal"] and equivalence["actual_tensors"] == 4608
    assert len(equivalence["records"]) == 2
    assert all(r["all_tensors_equal"] and r["tensors"] == 2304 for r in equivalence["records"])
    ticket = read(streamed_root / "ticket.json")
    assert ticket["checkpoint_index_sha256"] == checkpoint
    receiver = read(streamed_root / "small-ready.json")["identity"]
    with paired.open() as stream:
        ledger = [json.loads(line) for line in stream]
    assert len(ledger) == len({r["uid"] for r in ledger}) == publication["actual_questions"] == 100
    for r in ledger:
        assert r["dataset"] == "quality_chat@off" and r["execution_route"] == "compact_transfer"
        assert r["input_transformation"]["native_tail_document_tokens"] == 1024
        mapped = r["answers"]["mapped"]
        assert mapped["identity"] == r["answers"]["big"]["identity"] == receiver
        recipe = mapped["mapped_receipt"]["recipe"]
        assert recipe["train_weights_sha256"] == checkpoint
        assert recipe["block"] == 64 and recipe["kept_per_block"] == 8 and not recipe["selector"]
        assert recipe["source_student_index_sha256"] is None
        assert sorted(x["rank"] for x in mapped["load_receipts"]) == list(range(8))
        assert all(x["prefill_complete"] and x["identity"] == receiver for x in mapped["load_receipts"])
        assert mapped["original_input_ids_sha256"] == r["original_input_ids_sha256"]
        for arm in r["answers"].values():
            assert arm["status"] == "ok" and arm["generation"]["max_tokens"] == 2048
    return dict(
        checkpoint=checkpoint,
        quality={
            name: mean(r["answers"][key]["score"] for r in ledger)
            for name, key in (("mini", "small"), ("small", "big"), ("mapped", "mapped"))
        },
        quality_n=100,
        quality_panel="Official QuALITY · 100 questions",
        quality_prompt_tokens=[min(r["prompt_tokens"] for r in ledger), max(r["prompt_tokens"] for r in ledger)],
        quality_ledger_sha256=sha(paired),
        quality_answers=str(paired.resolve()),
        nomination_sha256=sha(directory / "nomination.json"),
        streamed_ticket_sha256=sha(streamed_root / "ticket.json"),
        source_projection_index_sha256=nomination["source_projection_index_sha256"],
        dev2_equivalence_sha256=sha(directory / "dev2-state-equivalence.json"),
        receiver_identity=receiver,
        receiver_ready_sha256=sha(streamed_root / "small-ready.json"),
        policy=policy,
        decode_equivalence="Cache-state equality on two prompts; full-answer batch invariance is not established.",
    )


def long_rows(a, distilled_quality, distilled_checkpoint):
    """Optional measured points; missing controls never become inferred ratios."""
    path = a.figures / "compact-long-speed.json"
    if not path.exists():
        return []
    data = read(path)
    source_by_run = {
        Path(s["path"]).parents[2].name + "/" + Path(s["path"]).parent.name: s
        for s in data["sources"]
        if "/results/" in s["path"] and s["path"].endswith("/summary.json")
    }
    true_gate = next(
        (s for s in data["sources"] if s["path"].endswith("compact-true-streamed/results/gate/summary.json")), None
    )
    directory = getattr(a, "compact_quality", None) or a.official.parent.parent / "compact-value-quality100"
    cq = compact_quality(directory, Path(true_gate["path"]).parents[2]) if true_gate and directory.exists() else None
    out = []
    for cell in data["cells"]:
        if cell["arm"] != "cpu" or cell["native_suffix"] != 1025:
            continue
        identity = json.loads(cell["identity"])
        genuine = identity["source"] == "mini6" and identity["projection"] == "cpu-streamed"
        distilled = identity["source"] == "distilled" and identity["weight_index_sha256"] == distilled_checkpoint
        if not ((genuine and cq) or (distilled and cell["original_tokens"] > 262144)):
            continue
        ref = next(
            (r for r in data["cells"] if r["run"] == cell["fastest_exact_prompt_native"] and r["arm"] == "native-full"),
            None,
        )
        if ref is None:
            continue
        assert cell["host"] == ref["host"] and cell["original_tokens"] == ref["original_tokens"]
        assert Counter(cell["prompt_hashes"]) == Counter(ref["prompt_hashes"])
        assert len(cell["rows"]) == cell["n"] == ref["n"]
        checkpoint = cq["checkpoint"] if genuine else distilled_checkpoint
        assert identity["weight_index_sha256"] == checkpoint
        audits = [r for r in data["audits"] if r["identity"] == identity]
        assert len(audits) == 2 and all(r["exact"] and r["equal"] == r["compared"] == 2304 for r in audits)
        if genuine:
            assert {r["uid"] for r in audits} == {
                r["uid"] for r in read(directory / "dev2-state-equivalence.json")["records"]
            }
        for r in cell["rows"]:
            assert r["identity"] == identity and r["status"] == "ok"
            raw = r["raw"]
            assert raw["native_suffix"] == raw["proof"]["suffix_tokens"] == 1025
            assert raw["original_input_ids_sha256"] == r["prompt_sha256"]
            ranks = raw["proof"]["ranks"]
            assert sorted(x["rank"] for x in ranks) == list(range(8))
            assert all(
                x["weight_index_sha256"] == checkpoint and x["head"] == 12 and x["nonce"] == raw["proof"]["nonce"]
                for x in ranks
            )
        refs = []
        for run in [cell["run"], ref["run"], audits[0]["run"]]:
            record = source_by_run[run]
            assert sha(Path(record["path"])) == record["sha256"]
            refs.append(record)
        base = (
            cq.copy()
            if genuine
            else dict(
                quality=distilled_quality,
                quality_n=12,
                quality_panel="Development RULER, QuALITY and LongBench v2 · 4 each",
                checkpoint=checkpoint,
            )
        )
        out.append(
            dict(
                base,
                name="Genuine Mini with fixed compression" if genuine else "Distilled Mini with fixed compression",
                tokens=cell["original_tokens"],
                n=cell["n"],
                native=ref["median_seconds"],
                transfer=cell["median_seconds"],
                source=sha(path),
                source_files=refs,
                control=ref["run"],
                prompt_hashes=cell["prompt_hashes"],
                timing_recipe=identity,
                cache_gate=[r["equal"] for r in audits],
                timing_native_suffix=1025,
                quality_at_timing_length=False,
            )
        )
    return out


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
    out.extend(long_rows(a, ds, inplace["weights_index_sha256"]))
    for r in out:
        r["speedup"] = r["native"] / r["transfer"]
    return sorted(out, key=lambda r: (r["name"], r["tokens"]))


def write(a, rows):
    f = a.figures / "quality-speed-frontier"
    colors = {
        "Small-assisted transfer (17 layers)": "#195b7d",
        "Distilled Mini with fixed compression": "#5b8868",
        "Genuine Mini with fixed compression": "#a56529",
    }
    names = [name for name in colors if any(r["name"] == name for r in rows)]
    xmax = max(4.0, max(r["speedup"] for r in rows) * 1.22)
    fig, axes = plt.subplots(1, len(names), figsize=(6.0 * len(names), 5.2), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names, strict=True):
        color = colors[name]
        rr = [r for r in rows if r["name"] == name]
        small, mini, y = (rr[0]["quality"][k] for k in ("small", "mini", "mapped"))
        ax.set(xlim=(0, xmax), ylim=(0, 1.02), xlabel="Native Small TTFT ÷ transfer TTFT")
        panel = rr[0]["quality_panel"].replace(" · ", "\n", 1)
        ax.set_title(name + "\n" + panel, fontsize=10, pad=12)
        ax.fill_between([3, xmax], small - 0.02, 1.02, color="#e4efe8", zorder=0)
        ax.axhline(small, color="#333f46", lw=1, ls="--", label=f"Small {small:.1%}")
        ax.axhline(mini, color="#8b8f93", lw=1, ls=":", label=f"Mini {mini:.1%} (quality only)")
        ax.axvline(3, color="#779384", lw=1, ls=":")
        ax.scatter([1], [small], color="#24292d", s=44, zorder=4)
        for i, r in enumerate(rr):
            x = r["speedup"]
            ax.scatter([x], [y], color=color, s=62, edgecolor="white", zorder=4)
            label = f"{r['tokens'] / 1024:g}K / {x:.2f}×"
            ax.annotate(
                label,
                (x, y),
                xytext=(0, 10 + 14 * i),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=color,
            )
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#e3e7e8")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Quality on each route’s labeled panel")
    fig.text(
        0.5,
        0.015,
        "Timing lengths label separate latency experiments; quality is NOT measured at those lengths.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(f.with_suffix(".png"), dpi=160)
    plt.close(fig)
    save(
        f.with_suffix(".json"),
        dict(
            development="4 each of QuALITY, RULER and LongBench v2; greedy original 2,048-token budget",
            timing="different held timing prompts; paired original IDs within each comparison; ratio of medians; n denotes distinct prompts",
            limitation="Short-panel quality is not evidence of long-context answer quality. Exact target-state gates do not establish full-answer batch invariance.",
            x_axis_max=xmax,
            rows=rows,
        ),
    )
    body = "".join(
        f"<tr><td>{escape(r['name'])}</td><td>{r['tokens']:,}</td><td>{r['n']}</td><td>{r['native']:.3f}s</td><td>{r['transfer']:.3f}s</td><td>{r['speedup']:.2f}×</td><td>{r['quality']['mapped']:.1%}</td><td>{r['quality']['small']:.1%}</td><td>{r['quality']['mini']:.1%}</td><td>{r['quality_n']}</td></tr>"
        for r in rows
    )
    panels = "".join(
        f"<li><b>{escape(name)}</b>: {escape(next(r['quality_panel'] for r in rows if r['name'] == name))}.</li>"
        for name in names
    )
    official_tasks = next((r["quality_datasets"] for r in rows if "quality_datasets" in r), {})
    genuine = next((r for r in rows if r["name"] == "Genuine Mini with fixed compression"), None)
    genuine_text = ""
    if genuine:
        lo, hi = genuine["quality_prompt_tokens"]
        genuine_text = f"<p>The genuine route uses six actual Mini visits over all original prefix tokens, the nominated V-only checkpoint, fixed 8-of-64 Small compression, and a 1,024-token native document tail. Its QuALITY100 prompts contain {lo:,}–{hi:,} tokens. The official mapping and streamed implementation are linked through two exact target-state comparisons, the checkpoint, receiver identity and fixed tail policy. This is not a 100-answer replay: the recorded batch-parity check differs on one of two generated continuations.</p>"
    f.with_suffix(
        ".html"
    ).write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling quality and speed</title>
<style>body{{max-width:1480px;margin:30px auto;padding:0 18px;font:16px/1.5 system-ui;color:#26363f}}h1{{font:600 35px Georgia,serif}}img{{width:100%}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:8px;text-align:right;border-bottom:1px solid #dae1e3}}td:first-child,th:first-child{{text-align:left}}section{{overflow-x:auto}}.note{{background:#f4f6f5;padding:14px}}</style>
<h1>Inkling transfer quality and speed</h1><p class="note"><b>Quality and latency come from different prompts.</b> Each panel names its actual quality cohort; every point reuses that measured cohort score. Labels such as 512K or 1M describe latency only, not demonstrated long-context retention. Compare quality with the controls within each panel, not across different benchmark mixtures.</p>
<ul>{panels}</ul><img alt="Quality versus prefill speedup, with separately identified benchmark cohorts and native controls" src="quality-speed-frontier.png">
<p>Shading marks ≥3× speed and quality within two percentage points of native Small. Each included serving route passed exact numerical equality of all 2,304 target-state tensors on two reference prompts. This is not a bitwise signed-zero audit or proof of long-answer equivalence.</p>
<section><table><tr><th>Route</th><th>Timing tokens</th><th>Timing n</th><th>Native Small</th><th>Transfer</th><th>Speedup</th><th>Transfer quality</th><th>Small quality</th><th>Mini quality</th><th>Quality n</th></tr>{body}</table></section>
{genuine_text}<p>The 17-layer route uses an equally weighted mean of completed 100-question panels: {escape(", ".join(official_tasks.values()))}. The distilled route uses Mini-derived token features and its separate development cohort. No route inherits another checkpoint’s quality.</p>
<p>Timings include request preparation through the first Small token, with a cold document cache; model loading and reusable vocabulary setup are excluded. Native controls use the same original prompt hashes on the same host. Only completed matched controls yield a speedup; pending long controls are omitted. n=1 is one actual request, without a confidence interval.</p>
<p><a href="official-hillclimb-current.html">Official benchmark results</a> · <a href="compact-value-quality100.html">Genuine Mini QuALITY100</a> · <a href="fixed-grid-development.html">Development comparisons</a> · <a href="compact-long-speed.html">All long timing measurements and pending controls</a> · <a href="quality-speed-frontier.json">Verified values and provenance hashes</a></p>""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("figures", "official", "window"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--compact-quality", type=Path, help="Optional official compact candidate directory")
    a = p.parse_args()
    write(a, collect(a))
