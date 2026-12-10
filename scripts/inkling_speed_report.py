"""Collect paired Inkling speed trials and render a standalone HTML report."""

import argparse
import hashlib
import json
import math
import tarfile
from collections import defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inkling_fixed_tail_html import svg

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/inkling/figures"
PHASES = [
    (
        "Small opening + coordination",
        "#a9b0b3",
        ("receiver_clock_handshake", "native_opening_capture", "receiver_clock", "native_head_capture"),
    ),
    ("Mini prefill + capture", "#a4cddd", ("mini_capture_and_embedding_export", "mini_capture_embeddings")),
    ("Mini + Small opening · concurrent", "#80b4ca", ("parallel_opening_and_mini",)),
    ("Allocate buffers", "#a19ab9", ("arena_allocation",)),
    ("Read source files", "#cdb78d", ("source_and_opening_load",)),
    ("Map + device copies", "#5a8b72", ("full_state_mapping_and_device_copies", "map_and_handoff")),
    ("Write target files", "#d0924d", ("target_serialization_and_hashing",)),
    (
        "Small load + suffix + first token",
        "#16567c",
        ("receiver_load_suffix_and_first_token", "receiver_to_first_token"),
    ),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_snapshot(root):
    profiles = []
    hash_by_uid = {}
    for summary in sorted(root.glob("*/summary.json")):
        name = summary.parent.name
        info = json.loads(summary.read_text())
        if "cells" not in info or "role" not in info:
            continue
        settings = json.loads((summary.parent / "latest-launch.json").read_text())["settings"]
        placement = json.loads((summary.parent / "placement.json").read_text())
        if any(p["actual_enable_prefix_caching"] for p in placement):
            raise ValueError("native source uses prefix caching")
        rows = []
        for path in sorted(summary.parent.glob("*.json")):
            row = json.loads(path.read_text())
            if isinstance(row, dict) and row.get("status") == "ok":
                uid, prompt_hash = row["uid"], row["input_ids_sha256"]
                if hash_by_uid.setdefault(uid, prompt_hash) != prompt_hash:
                    raise ValueError("native source prompt mismatch")
                rows.append(
                    {k: row[k] for k in ("uid", "prompt_tokens", "input_ids_sha256", "output_ids", "call_seconds")}
                )
        if len({r["uid"] for r in rows}) != len(rows):
            raise ValueError("native source duplicate question")
        groups = defaultdict(list)
        for row in rows:
            groups[row["prompt_tokens"]].append(row["call_seconds"])
        cells = [dict(prompt_tokens=n, n=len(v), median_seconds=median(v)) for n, v in sorted(groups.items())]
        if any(c["n"] != 3 for c in cells) or len(rows) != sum(c["n"] for c in info["cells"]):
            raise ValueError("native cells require all three frozen trials")
        profiles.append(
            dict(
                name=name,
                role=info["role"],
                tp=info["tp"],
                chunk_tokens=settings["max_num_batched_tokens"],
                cells=cells,
                rows=rows,
                source=str(summary),
                source_sha256=sha(summary),
                hostname=placement[0]["hostname"],
            )
        )
    return profiles


def native_service_snapshot(path):
    source = json.loads(path.read_text())
    if source.get("complete") is not True:
        raise ValueError("native service reference is incomplete")
    deployment = source["deployment"]
    if deployment["settings"]["enable_prefix_caching"]:
        raise ValueError("native service reference uses prefix caching")
    rows, groups = [], defaultdict(list)
    for row in source["records"]:
        if row["status"] != "ok" or row["arm"] != "native-small":
            raise ValueError("native service reference contains a failed or different arm")
        tokens = row["input_ids"]
        token_hash = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        seconds = row["client_ttft_ms"] / 1000
        rows.append(dict(uid=row["uid"], input_ids_sha256=token_hash, prompt_tokens=len(tokens), call_seconds=seconds))
        groups[len(tokens)].append(seconds)
    if any(len(group) != 3 for group in groups.values()):
        raise ValueError("native service reference requires three prompts per length")
    return dict(
        name="native-service-" + deployment["hostname"],
        role="small",
        tp=deployment["settings"]["tensor_parallel_size"],
        chunk_tokens=deployment["settings"]["max_num_batched_tokens"],
        hostname=deployment["hostname"],
        rows=rows,
        cells=[dict(prompt_tokens=n, n=len(v), median_seconds=median(v)) for n, v in sorted(groups.items())],
        source=str(path),
        source_sha256=sha(path),
    )


def tuned_reference(profiles, run):
    hashes = {pair["input_ids_sha256"] for pair in run["pairs"]}
    length = max(cell["prompt_tokens"] for cell in run["cells"])
    candidates = [
        profile
        for profile in profiles
        if profile["role"] == "small"
        and profile["hostname"] == run["hostname"]
        and hashes <= {row["input_ids_sha256"] for row in profile["rows"]}
    ]
    if not candidates:
        raise ValueError("missing same-host optimized native control for these prompts")
    return min(candidates, key=lambda p: next(c["median_seconds"] for c in p["cells"] if c["prompt_tokens"] == length))


def tail_snapshot(path):
    source = json.loads(path.read_text())
    by_question, by_tail = defaultdict(dict), defaultdict(list)
    for row in source["records"]:
        if row["status"] != "ok" or row["prompt_tokens"] != 32768:
            raise ValueError("tail sweep requires successful 32K cases")
        if row["arm"] == "mapped":
            tail = row["native_tail_tokens"] - 1
            key = row["original_input_ids_sha256"]
            if tail in by_question[key]:
                raise ValueError("duplicate tail trial")
            seconds = row["client_ttft_ms"] / 1000
            by_question[key][tail] = seconds
            by_tail[tail].append(seconds)
    if len(by_question) != 3 or any(set(values) != {0, 64, 1024} for values in by_question.values()):
        raise ValueError("tail sweep requires all three tails on each of three prompts")
    return dict(
        source=str(path),
        source_sha256=sha(path),
        cells=[
            dict(tail_tokens=tail, n=len(values), median_seconds=median(values))
            for tail, values in sorted(by_tail.items())
        ],
        pairs=[dict(input_ids_sha256=key, seconds=values) for key, values in by_question.items()],
        delta_1024_minus_64=median(values[1024] - values[64] for values in by_question.values()),
        delta_64_minus_0=median(values[64] - values[0] for values in by_question.values()),
    )


def quality_snapshot(path):
    path = Path(path)
    source = json.loads(path.read_text())
    if source.get("complete") is not True:
        raise ValueError("quality source is incomplete")
    rows = []
    hashes = {}
    for row in source["records"]:
        if row["status"] != "ok" or row["scoring"]["score_status"] != "scored":
            raise ValueError("quality source contains an unsuccessful answer")
        if hashes.setdefault(row["uid"], row["input_ids_sha256"]) != row["input_ids_sha256"]:
            raise ValueError("quality arms have different prompts")
        rows.append(
            dict(
                uid=row["uid"],
                arm=row["arm"],
                input_ids_sha256=row["input_ids_sha256"],
                score=row["scoring"]["score"],
                correct=row["scoring"]["correct"],
                generation=row["result"]["generation"],
                finish=row["result"]["response"]["finish"],
                output_tokens=row["result"]["response"].get("gen_tokens"),
                whole_continuation_seconds=row["result"].get("elapsed_seconds"),
            )
        )
    result = dict(source=str(path), source_sha256=sha(path), rows=rows)
    for name in ("official-summary.json", "decode-diagnostics.json"):
        evidence = path.parent / name
        if evidence.exists():
            result[name] = dict(
                source=str(evidence), source_sha256=sha(evidence), data=json.loads(evidence.read_text())
            )
    return result


def transfer_snapshot(label, path):
    path = Path(path)
    if path.suffix == ".gz":
        with tarfile.open(path) as archive:
            members = [
                m
                for m in archive.getmembers()
                if m.isfile() and m.name.startswith("measurements/") and m.name.endswith(".json")
            ]
            loaded = [json.load(archive.extractfile(m)) for m in members]
            deployment = next(
                value for m, value in zip(members, loaded, strict=True) if m.name == "measurements/deployment.json"
            )
            records = [r for r in loaded if isinstance(r, dict) and r.get("arm") in {"mapped", "native-small"}]
        source = path
    else:
        source = path / "summary.json"
        summary = json.loads(source.read_text())
        records = summary["records"]
        deployment = json.loads((path / "deployment.json").read_text())
    failed = [row for row in records if row.get("status") != "ok"]
    if any("OutOfMemoryError" not in row.get("error", "") for row in failed):
        raise ValueError(f"{label} contains an unexplained unsuccessful request")
    failed_lengths = {row["prompt_tokens"] for row in failed}
    records = [row for row in records if row["prompt_tokens"] not in failed_lengths]
    by_question = defaultdict(dict)
    for row in records:
        if row["arm"] in by_question[row["uid"]]:
            raise ValueError("duplicate transfer request")
        by_question[row["uid"]][row["arm"]] = row
    by_length = defaultdict(list)
    pairs = []
    for uid, arms in by_question.items():
        if set(arms) != {"mapped", "native-small"}:
            raise ValueError("incomplete native/transfer pair")
        mapped, native = arms["mapped"], arms["native-small"]
        if (
            mapped["original_input_ids_sha256"] != native["original_input_ids_sha256"]
            or mapped["prompt_tokens"] != native["prompt_tokens"]
        ):
            raise ValueError("paired prompt changed")
        phases = {k: v / 1000 for k, v in mapped["phases_ms"].items()}
        known = {key for _, _, aliases in PHASES for key in aliases}
        if set(phases) - known or not math.isclose(
            sum(phases.values()), mapped["client_ttft_ms"] / 1000, abs_tol=0.002
        ):
            raise ValueError("timing components do not cover full TTFT")
        pair = dict(
            uid=uid,
            input_ids_sha256=mapped["original_input_ids_sha256"],
            prompt_tokens=mapped["prompt_tokens"],
            native_seconds=native["client_ttft_ms"] / 1000,
            mapped_seconds=mapped["client_ttft_ms"] / 1000,
            native_suffix_tokens=mapped.get("native_tail_tokens", mapped.get("native_suffix_tokens")),
            phases_seconds=phases,
        )
        pairs.append(pair)
        by_length[pair["prompt_tokens"]].append(pair)
    cells = []
    for length, group in sorted(by_length.items()):
        if len(group) != 3:
            raise ValueError("transfer cells require three paired trials")
        middle = sorted(group, key=lambda r: r["mapped_seconds"])[1]
        cells.append(
            dict(
                prompt_tokens=length,
                n=3,
                native_seconds=median(r["native_seconds"] for r in group),
                mapped_seconds=middle["mapped_seconds"],
                phases_seconds=middle["phases_seconds"],
                native_suffix_tokens=middle["native_suffix_tokens"],
                paired_speedup_median=median(r["native_seconds"] / r["mapped_seconds"] for r in group),
            )
        )
    settings = {role: deployment[role]["settings"] for role in ("mini", "small")}
    if deployment["mini"]["hostname"] != deployment["small"]["hostname"]:
        raise ValueError("transfer sources and receiver must share a timing host")
    for role in settings:
        if settings[role]["enable_prefix_caching"]:
            raise ValueError("paired transfer deployment uses prefix caching")
    return dict(
        label=label,
        source=str(source),
        source_sha256=sha(source),
        cells=cells,
        pairs=pairs,
        failed_requests=[{k: row.get(k) for k in ("uid", "arm", "status", "prompt_tokens", "error")} for row in failed],
        source_tp=settings["mini"]["tensor_parallel_size"],
        target_tp=settings["small"]["tensor_parallel_size"],
        source_chunk_tokens=settings["mini"]["max_num_batched_tokens"],
        target_chunk_tokens=settings["small"]["max_num_batched_tokens"],
        precision=deployment.get("precision", "highest"),
        mapper_dtype=deployment.get("mapper_dtype"),
        mapper_index_sha256=deployment.get("mapper_index_sha256"),
        hostname=deployment["mini"]["hostname"],
        scope=deployment["scope"],
    )


def time_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e8e6df", linewidth=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b2a9")
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_ylabel("Time to first token (seconds)")


def transfer_figure(run, tuned_native):
    fig, ax = plt.subplots(figsize=(11.8, 4.5))
    time_style(ax)
    tuned_by_length = {cell["prompt_tokens"]: cell for cell in tuned_native["cells"]}
    tuned_hashes = {row["input_ids_sha256"]: row["prompt_tokens"] for row in tuned_native["rows"]}
    if any(tuned_hashes.get(pair["input_ids_sha256"]) != pair["prompt_tokens"] for pair in run["pairs"]):
        raise ValueError("separate tuned native control has different original prompts")
    active = set()
    for index, cell in enumerate(run["cells"]):
        bottom = 0
        for name, color, aliases in PHASES:
            value = sum(cell["phases_seconds"].get(alias, 0) for alias in aliases)
            if value:
                ax.bar(
                    index - 0.14,
                    value,
                    bottom=bottom,
                    width=0.36,
                    color=color,
                    label=name if name not in active else None,
                )
                active.add(name)
                bottom += value
        ax.annotate(
            f"{cell['mapped_seconds']:.2f} s",
            (index - 0.14, bottom),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            weight="bold",
        )
        native = cell["native_seconds"]
        ax.plot(
            [index + 0.12, index + 0.42],
            [native, native],
            color="#181c1e",
            lw=3,
            label="Native Small · same receiver" if index == 0 else None,
        )
        ax.annotate(f"{native:.2f} s", (index + 0.27, native), xytext=(0, 6), textcoords="offset points", ha="center")
        tuned = tuned_by_length[cell["prompt_tokens"]]["median_seconds"]
        ax.plot(
            [index + 0.12, index + 0.42],
            [tuned, tuned],
            color="#7b8184",
            lw=2,
            linestyle=(0, (3, 2)),
            label="Native Small · separate 8K-chunk run" if index == 0 else None,
        )
    ax.set_xticks(
        range(len(run["cells"])), [f"{c['prompt_tokens'] // 1024}K\nn = {c['n']} paired" for c in run["cells"]]
    )
    ax.set_xlabel("Full original prompt length")
    upper = max(
        max(c["mapped_seconds"], c["native_seconds"], tuned_by_length[c["prompt_tokens"]]["median_seconds"])
        for c in run["cells"]
    )
    ax.set_ylim(0, upper * 1.20)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.02), ncol=3, frameon=False, fontsize=9)
    return svg(fig)


def transfer_table(run, reference):
    cells = run["cells"]
    headers = "".join(f"<th>{cell['prompt_tokens'] // 1024}K</th>" for cell in cells)
    rows = []
    for label, _, aliases in PHASES:
        values = [sum(cell["phases_seconds"].get(key, 0) for key in aliases) for cell in cells]
        if any(values):
            rows.append(
                "<tr><th>" + escape(label) + "</th>" + "".join(f"<td>{value:.3f}</td>" for value in values) + "</tr>"
            )
    tuned = {cell["prompt_tokens"]: cell["median_seconds"] for cell in reference["cells"]}
    for label, values in [
        ("Total transfer", [cell["mapped_seconds"] for cell in cells]),
        ("Native Small · paired receiver", [cell["native_seconds"] for cell in cells]),
        ("Native Small · separate optimized run", [tuned[cell["prompt_tokens"]] for cell in cells]),
    ]:
        rows.append(
            "<tr><th>" + escape(label) + "</th>" + "".join(f"<td>{value:.3f}</td>" for value in values) + "</tr>"
        )
    return (
        '<details><summary>Full timing breakdown in seconds</summary><div class="table-scroll"><table><thead><tr><th>Stage / control</th>'
        + headers
        + "</tr></thead><tbody>"
        + "".join(rows)
        + '</tbody></table></div><p class="meta">Stages belong to the request at the median total transfer time; rounded values may differ slightly from the displayed total.</p></details>'
    )


def native_figure(profiles):
    fig, ax = plt.subplots(figsize=(11.8, 3.8))
    time_style(ax)
    selected = {p["name"]: p for p in profiles}
    for name, label, color, marker in [
        ("mini-tp8-chunk8192", "Native Mini · TP8 · chunks 8K", "#6ba7c1", "o"),
        ("small-tp8-chunk8192", "Native Small · TP8 · chunks 8K", "#16567c", "s"),
    ]:
        profile = selected[name]
        x = [cell["prompt_tokens"] for cell in profile["cells"]]
        y = [cell["median_seconds"] for cell in profile["cells"]]
        ax.plot(x, y, color=color, marker=marker, lw=2, ms=7, label=label)
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            ax.annotate(
                f"{b:.3f} s",
                (a, b),
                xytext=(18, 15 if name.startswith("small") else 1)
                if i == 0
                else (0, 8 if name.startswith("small") else -16),
                textcoords="offset points",
                ha="left" if i == 0 else "center",
                fontsize=9,
            )
    ax.set_xscale("log", base=2)
    ticks = [4096, 16384, 32768, 65536]
    ax.set_xticks(ticks, [f"{n // 1024}K" for n in ticks])
    ax.set_xlabel("Full original prompt length")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(frameon=False, loc="upper left")
    return svg(fig)


def tail_figure(sweep):
    fig, ax = plt.subplots(figsize=(11.8, 2.65))
    time_style(ax)
    cells = sweep["cells"]
    bars = ax.bar(
        range(len(cells)),
        [cell["median_seconds"] for cell in cells],
        width=0.45,
        color=["#a4cddd", "#478aaa", "#16567c"],
    )
    ax.bar_label(bars, labels=[f"{cell['median_seconds']:.3f} s" for cell in cells], padding=4)
    ax.set_xticks(range(len(cells)), [str(cell["tail_tokens"]) for cell in cells])
    ax.set_xlabel("Document tokens reread by Small at the end of a 32K prompt")
    ax.set_ylim(0, max(cell["median_seconds"] for cell in cells) * 1.2)
    return svg(fig)


def html(snapshot):
    runs = snapshot["transfers"]
    latest = runs[-1]
    largest = latest["cells"][-1]
    native_by_name = {p["name"]: p for p in snapshot["native"]}
    tuned_native = tuned_reference(snapshot["native"], latest)
    mini32 = next(
        c["median_seconds"] for c in native_by_name["mini-tp8-chunk8192"]["cells"] if c["prompt_tokens"] == 32768
    )
    small32 = next(
        c["median_seconds"] for c in native_by_name["small-tp8-chunk8192"]["cells"] if c["prompt_tokens"] == 32768
    )
    old_mini32 = next(c["median_seconds"] for c in native_by_name["mini-tp8"]["cells"] if c["prompt_tokens"] == 32768)
    old_small32 = next(c["median_seconds"] for c in native_by_name["small-tp8"]["cells"] if c["prompt_tokens"] == 32768)
    options = "".join(
        f'<option value="run-{i}" {"selected" if i == len(runs) - 1 else ""}>{escape(run["label"])}</option>'
        for i, run in enumerate(runs)
    )
    panels = []
    for i, run in enumerate(runs):
        reference = tuned_reference(snapshot["native"], run)
        reference_boundary = (
            "The dashed reference includes client timing."
            if reference["name"].startswith("native-service-")
            else "The dashed reference times the synchronous engine call and excludes outer HTTP transport."
        )
        tails = sorted({c["native_suffix_tokens"] for c in run["cells"]})
        desc = (
            f"Mini TP{run['source_tp']} → Small TP{run['target_tp']}. Prefill chunks {run['source_chunk_tokens']:,} / {run['target_chunk_tokens']:,} tokens. "
            f"Native suffix {' / '.join(map(str, tails))} tokens, including the final prompt token. All timing includes the native opening and transfer buffer allocation."
        )
        if run.get("notes"):
            desc += " " + run["notes"]
        if failed := run.get("failed_requests"):
            lengths = ", ".join(str(n // 1024) + "K" for n in sorted({r["prompt_tokens"] for r in failed}))
            desc += (
                f" {lengths} transfer ran out of GPU memory; no successful transfer latency is plotted at that length."
            )
        for cell in run["cells"]:
            measured = [
                pair["mapped_seconds"] for pair in run["pairs"] if pair["prompt_tokens"] == cell["prompt_tokens"]
            ]
            if len(run["cells"]) == 1 or max(measured) > 3 * cell["mapped_seconds"]:
                desc += (
                    f" Individual {cell['prompt_tokens'] // 1024}K transfer trials: "
                    + ", ".join(f"{value:.3f} s" for value in measured)
                    + ". First-request overhead remains included in the sample."
                )
        comparisons = "".join(
            f"<p><b>{escape(extra['label'])}</b></p>"
            + transfer_table(extra, tuned_reference(snapshot["native"], extra))
            for extra in run.get("additional_comparisons", [])
        )
        panels.append(
            f'<div class="run" id="run-{i}" {"hidden" if i != len(runs) - 1 else ""}><p class="meta">{escape(desc)}</p><figure><img alt="{escape(run["label"])} end-to-end timing by context length" src="{transfer_figure(run, reference)}"><figcaption>Each stack is the transfer request at the median total latency. Black segments show the paired native control with the same receiver settings and client timing. Dashed segments show separate native timings with TP8 and 8K-token chunks on the same host and identical prompts. {reference_boundary} Timing starts with resident model and mapper weights.</figcaption></figure>{transfer_table(run, reference)}{comparisons}</div>'
        )
    tail_html = ""
    if sweep := snapshot.get("tail_sweep"):
        tail_html = f'''<section id="tail"><h2>Small’s fixed document tail</h2>
<figure><img alt="Measured total transfer latency with document tails of zero, 64 and 1,024 tokens" src="{tail_figure(sweep)}">
<figcaption>Full 48-step donor with GPU-memory BF16 mapping; three paired prompts per setting. Every request also includes Small’s 12-token opening and final prompt token. The median within-prompt change for a 64-token tail versus zero was {sweep["delta_64_minus_0"] * 1000:+.1f} ms. Removing the 64-token tail did not give a consistent paired speedup. A 1,024-token tail versus 64 added {sweep["delta_1024_minus_64"] * 1000:.1f} ms.</figcaption></figure></section>'''
    quality = snapshot.get("quality_notes", [])
    quality_html = "".join(f"<p>{escape(note)}</p>" for note in quality)
    if previous := snapshot.get("previous_quality_notes"):
        quality_html += (
            "<details><summary>Earlier implementation checks</summary>"
            + "".join(f"<p>{escape(note)}</p>" for note in previous)
            + "</details>"
        )
    if not quality:
        quality_html = "<p>The speed experiments below measure a single output token. Full-answer quality for the new speed configurations is still being checked.</p>"
    fastest = next(c["median_seconds"] for c in tuned_native["cells"] if c["prompt_tokens"] == largest["prompt_tokens"])
    fastest = min(fastest, largest["native_seconds"])
    ratio = fastest / largest["mapped_seconds"]
    comparison = (
        "effectively tied at this sample size"
        if abs(ratio - 1) < 0.01
        else (
            f"{1 / ratio:.2f}× the native latency"
            if ratio < 1
            else f"{ratio:.2f}× speedup; {100 * (1 - 1 / ratio):.0f}% shorter TTFT"
        )
    )
    headline_note = f"<p>{escape(snapshot['headline_note'])}</p>" if snapshot.get("headline_note") else ""
    stamp = datetime.fromisoformat(snapshot["as_of"]).strftime("%d %b %Y, %H:%M UTC")
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling Mini → Small | Prefill speed</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#fff;color:#253139;font:16px/1.55 system-ui,sans-serif}}main{{max-width:1260px;margin:auto;padding:36px clamp(18px,4vw,60px) 60px}}h1,h2{{line-height:1.16;letter-spacing:-.03em;margin:0 0 .5em}}h1{{font-size:clamp(30px,4vw,46px)}}h2{{font-size:25px}}p{{max-width:94ch;margin:.5em 0}}nav{{display:flex;gap:24px;flex-wrap:wrap;margin:20px 0}}a{{color:#16567c;text-underline-offset:3px}}.meta,figcaption{{color:#53636b;font-size:14px}}section{{padding:25px 0 22px;border-top:1px solid #d4dbdf}}figure{{margin:16px 0 0;overflow-x:auto}}img{{display:block;width:100%;height:auto;min-width:640px}}figcaption{{margin-top:8px}}select{{font:inherit;padding:5px;color:#16567c;background:white;border:1px solid #acb9bf;border-radius:4px;max-width:100%}}label{{margin-right:8px}}details{{margin-top:18px}}summary{{cursor:pointer;color:#16567c}}.table-scroll{{overflow-x:auto}}table{{border-collapse:collapse;font-size:14px;margin-top:12px}}th,td{{padding:7px 14px;border-bottom:1px solid #e0e5e7;text-align:right;white-space:nowrap}}th:first-child{{text-align:left}}[hidden]{{display:none!important}}
</style><main><header><h1>Mini → Small prefill speed</h1><p class="meta">{stamp} · Eight H100s per timing host · Three paired prompts per length</p>
<p>The highlighted configuration, <b>{escape(latest["label"])}</b>, takes <b>{largest["mapped_seconds"]:.3f} s</b> at {largest["prompt_tokens"] // 1024}K. The fastest measured native Small result is <b>{fastest:.3f} s</b> — {comparison}. Its paired receiver control takes {largest["native_seconds"]:.3f} s.</p>{headline_note}
<nav><a href="#transfer">Complete transfer timing</a><a href="#native">Native model costs</a><a href="#quality">Quality checks</a><a href="fixed-tail-results.html">Benchmark quality graphs</a></nav></header>
<section id="transfer"><h2>Complete transfer timing</h2><label for="profile">Configuration</label><select id="profile">{options}</select>{"".join(panels)}</section>
{tail_html}
<section id="native"><h2>Native model costs after tuning prefill</h2><p>At 32K, native Mini takes {mini32:.3f} s and native Small takes {small32:.3f} s using 8,192-token prefill chunks. Their difference is {small32 - mini32:.3f} s. Transfer must also fit its mapping, cache movement and Small’s remaining work into the time budget.</p>
<figure><img alt="Native-only Mini and Small first-token latency with TP8 and 8192-token chunks" src="{native_figure(snapshot["native"])}"><figcaption>These curves measure each model’s full uncached prompt through one returned token using a synchronous engine call, excluding outer HTTP transport, with resident weights and a 128-token runtime warmup. Each point is the median of three prompts. TP denotes GPUs per model.</figcaption></figure><p>Increasing prefill chunks from 1,024 to 8,192 tokens reduced native Mini’s 32K time from {old_mini32:.3f} to {mini32:.3f} s. Native Small improved from {old_small32:.3f} to {small32:.3f} s.</p></section>
<section id="quality"><h2>Quality checks</h2>{quality_html}<p class="meta">The <a href="fixed-tail-results.html">benchmark quality report</a> labels the mapper and fixed-tail policy used for its scores.</p></section>
<footer class="meta"><a href="fixed-tail-speed.json">Download the plotted measurements and provenance</a></footer></main>
<script>document.querySelector('#profile').addEventListener('change',event=>{{for(const run of document.querySelectorAll('.run'))run.hidden=run.id!==event.target.value;}});</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path)
    parser.add_argument("--native-control", type=Path, action="append", default=[])
    parser.add_argument("--tail-sweep", type=Path)
    parser.add_argument(
        "--transfer",
        action="append",
        default=[],
        help="Display label=path to measurement directory or original archive",
    )
    parser.add_argument("--quality-notes", type=Path, help="JSON array of verified quality status statements")
    parser.add_argument("--quality-source", action="append", default=[], type=Path, help="Complete scored canary JSON")
    parser.add_argument("--snapshot", type=Path, default=FIGURES / "fixed-tail-speed.json")
    parser.add_argument("--output", type=Path, default=FIGURES / "fixed-tail-speed.html")
    args = parser.parse_args()
    if args.native_root:
        snapshot = dict(
            as_of=datetime.now(UTC).isoformat(),
            native=native_snapshot(args.native_root),
            transfers=[transfer_snapshot(*item.split("=", 1)) for item in args.transfer],
        )
        snapshot["native"].extend(native_service_snapshot(path) for path in args.native_control)
        if args.tail_sweep:
            snapshot["tail_sweep"] = tail_snapshot(args.tail_sweep)
        if args.quality_notes:
            snapshot["quality_notes"] = json.loads(args.quality_notes.read_text())
        snapshot["quality_sources"] = [quality_snapshot(path) for path in args.quality_source]
    else:
        snapshot = json.loads(args.snapshot.read_text())
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "inkling-speed",
            "font.size": 11,
            "axes.labelcolor": "#37474d",
            "text.color": "#263439",
        }
    )
    content = html(snapshot)
    if args.native_root:
        args.snapshot.write_text(json.dumps(snapshot, indent=2) + "\n")
    args.output.write_text(content, encoding="utf-8")
    print(str(args.output))


if __name__ == "__main__":
    main()
