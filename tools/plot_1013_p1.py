#!/usr/bin/env python3
"""One long bar chart of the 1013 sweep for one pair: every benchmark as a bar group, accuracy with 95%
document-clustered bootstrap CIs (black error bars), computed AT PLOT TIME from the raw per-question result files
(native caches, transfer caches, reasoning result files) with the same functions as the report
(`tools/sweep1013_report.analyze_off`, `tools/reason_ci.analyze_think`, `training_card`) -- no intermediate JSON.

Supergroups (separated by vertical lines): short context reasoning off | short context reasoning on |
long context reasoning off | long context reasoning on | generation reasoning off (1014: DevEval pass@1, QMSum key-fact
recall; per-item scores of tools/gen_analyze.py, same clustered bootstrap; the 8B without context (Bq) as a dashed
dark-grey line; groups without scored results are skipped). Bars per group, left to right: A native (white),
ridge / HeteroFold / KVLingo generic (blue / orange / green), the same three task-specific maps where they exist
(same hue, lighter), then on thinking-on and generation groups whose cfg JSON has them the 1015 A + FT (task) arms
(the 1.7B fully fine-tuned on the task, kvt/sft_small.py, generating alone; cfg "sft:<checkpoint>": "FT distill-8B"
= CE + KL to the 8B on the 8B's finished responses, pink; "FT gold" = CE on gold answers, purple; translucent like the
task maps; LongBench v2 hatched: tiny training set), an extra native model
(--extra-native, default 4B: grey, scored alone with the identical protocol / items / seed as B's native), B native
(black). Arms
named in the cfg JSON without scored results show "pending". All bars outlined. A light grey line across each group = pure-guessing
accuracy computed from the eval items themselves (tools/chance_levels.py). Each group's label carries n (questions scored, the
common prefix so far for thinking-on) and, for task-specific maps, the training data used.

    python tools/plot_1013_p1.py --cfgs cfgs.json --pair 1.7B-8B --out plots/1013_p1_accuracy.png
(prints every plotted number with its n, so the bars can be checked against the result files).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PRETTY = {
    "hellaswag": "HellaSwag", "piqa": "PIQA", "arc_challenge": "ARC-Challenge", "zebralogic": "ZebraLogic",
    "quality_d50q10": "QuALITY", "contractnli_d50q10": "ContractNLI", "bamboo_paperqa_16k": "BAMBOO PaperQA",
    "longhealth_test": "LongHealth", "longbench2_28k": "LongBench v2",
    "deveval": "DevEval (code)", "qmsum": "QMSum (summarization)",
}
SUPER = (
    ("short context · reasoning off", "off", ("hellaswag", "piqa", "arc_challenge")),
    ("short context · reasoning on", "on", ("zebralogic",)),
    ("long context · reasoning off", "off",
     ("quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k")),
    ("long context · reasoning on", "on",
     ("quality_d50q10_think", "contractnli_d50q10_think", "bamboo_paperqa_16k_think", "longhealth_test_think",
      "longbench2_28k_think")),
    ("generation · reasoning off", "gen", ("deveval", "qmsum")),
)
TASK_OF = {"zebralogic": "zebralogic", "quality_d50q10_think": "quality", "contractnli_d50q10_think": "contractnli",
           "bamboo_paperqa_16k_think": "bamboo", "longhealth_test_think": "longhealth",
           "longbench2_28k_think": "longbench2", "deveval": "deveval", "qmsum": "qmsum"}
BQ_COLOR = "#404040"  # generation groups: the decode model without context (Bq), dashed
SHORT_OUT_BG, LONG_OUT_BG = "#e8f5e9", "#fdecea"  # background: short output (reasoning off) / long (reasoning on, gen)
METHODS = (("ridge", "#1f77b4"), ("HeteroFold", "#ff7f0e"), ("KVLingo", "#2ca02c"))
TASK_ALPHA = 0.38
FT_COLORS = {"FT distill-8B": "#e377c2", "FT gold": "#9467bd"}  # A + FT (task): distill pink, gold purple
FT_ORDER = tuple(FT_COLORS)
FT_FALLBACK = "#ddd0ea"
FT_HATCH = {"longbench2_28k_think": "//"}  # FT on a tiny training set (13 items): hatched + labelled
FT_CAPTION = ("A + FT = the 1.7B fully fine-tuned on the task's train split, generating alone: lr fixed from DevEval "
              "repo-CV, applied unchanged; epoch by each bench's val. FT ids = the map's train ids minus unfinished 8B "
              "responses (DevEval 12/454, QMSum 0, thinking-on: per bench).")
EXTRA_NATIVE_COLOR = "#9e9e9e"  # a third native model (default Qwen3-4B), solid: native, not task-specific


def ft_methods(e: dict) -> list[str]:
    """A + FT (task) arms (kind "ft", arm A@sft:<name>) present in a thinking-on / generation result (scored rows or
    pending entries), distill first. LoRA arms are no longer drawn (2026-10-16)."""
    found = {r["method"] for r in e.get("rows", []) if r.get("kind") == "ft"}
    for pe in e.get("pending", []):
        lab = pe.get("label", "")
        if pe.get("arm", "").startswith("A@sft:") and lab.startswith("A + ") and lab.endswith(" (task)"):
            found.add(lab[len("A + "):-len(" (task)")])
    return sorted(found, key=lambda m: (FT_ORDER.index(m) if m in FT_ORDER else 99, m))


def ft_color(method: str) -> str:
    return FT_COLORS.get(method, FT_FALLBACK)


def pretty(bench: str) -> str:
    return PRETTY.get(bench.removesuffix("_think"), bench)


def collect_extra_native(d: dict, pair: str, extra: str) -> None:
    """The ``extra`` model's native rows (arm "A" of the pseudo pair <extra>-<B>: native files are model-keyed) on
    the SAME items as the plotted B native: thinking off = the native-cache rows paired with B's (A ∩ B ids), thinking
    on = the first n items the main entry scores (first pass + out-of-budget retry), generation = every item."""
    import reason_ci as RC
    import sweep1013_report as R

    _a, b = RC.split_pair(pair)
    xp = f"{extra}-{b}"
    for _, regime, benches in SUPER:
        for bench in benches:
            main = d.get(f"{pair}/{regime}/{bench}")
            if not main:
                continue
            try:
                if regime == "gen":
                    import gen_analyze as GA

                    e = GA.analyze_gen(bench, xp, [], natives=("A",))
                elif regime == "off":
                    e = R.analyze_off(bench, xp, [], natives=("A", "B"))
                else:
                    e = RC.analyze_think(bench, xp, [], examples=main.get("n") or 10**6, natives=("A",))
            except Exception as ex:  # noqa: BLE001
                print(f"[plot] {bench}: {extra} native skipped ({type(ex).__name__}: {ex})")
                continue
            r = next((rr for rr in e.get("rows", []) if rr["arm"] == "A"), None)
            if r is not None:
                d[f"{pair}/{regime}/{bench}/extra"] = r


def collect(cfgs: dict, pair: str, examples: int | None) -> dict:
    """Score every arm from the raw result files (same code path as tools/sweep1013_report.py)."""
    import reason_ci as RC
    import sweep1013_report as R

    d: dict = {}
    gmaps = RC.maps_from_cfgs(cfgs, pair, None)
    for _, regime, benches in SUPER:
        for bench in benches:
            if regime == "gen":  # per-item scores (tools/gen_analyze.py); missing results -> status pending, skipped
                try:
                    import gen_analyze as GA

                    d[f"{pair}/gen/{bench}"] = GA.analyze_gen(bench, pair, RC.maps_from_cfgs(cfgs, pair, bench))
                except Exception as e:  # noqa: BLE001
                    print(f"[plot] {bench}: skipped ({type(e).__name__}: {e})")
                continue
            if regime == "off":
                d[f"{pair}/off/{bench}"] = R.analyze_off(bench, pair, gmaps)
            else:
                maps = RC.maps_from_cfgs(cfgs, pair, bench)
                if examples is not None:
                    d[f"{pair}/on/{bench}"] = RC.analyze_think(bench, pair, maps, examples=examples)
                    continue
                # every arm at the largest set it has scored: the full eval set where complete, else the n=100
                # screen (e.g. the LoRA arms are screen-only by spec); each bar states its own n
                full = RC.analyze_think(bench, pair, maps, examples=10**6)
                scr = RC.analyze_think(bench, pair, maps, examples=RC.SCREEN)
                if full.get("status") != "ok" or not full.get("rows"):
                    d[f"{pair}/on/{bench}"] = scr
                    continue
                have = {r["label"] for r in full["rows"]}
                full["rows"] += [r for r in scr.get("rows", []) if r["label"] not in have]
                have = {r["label"] for r in full["rows"]}
                full["pending"] = ([pe for pe in full.get("pending", []) if pe.get("label") not in have]
                                   + [pe for pe in scr.get("pending", []) if pe.get("label") not in have
                                      and pe.get("label") not in {q.get("label") for q in full.get("pending", [])}])
                d[f"{pair}/on/{bench}"] = full
    a, b = RC.split_pair(pair)
    block = next((v for k, v in cfgs.items() if RC.split_pair(k) == (a, b)), {}) or {}
    for method, kinds in block.items():
        for kind, cfg in (kinds or {}).items():
            if cfg:
                task = kind.split(":", 1)[1] if kind.startswith("task:") else None
                d[f"{pair}/card/{method}/{kind}"] = R.training_card(cfg, pair, task_bench=task)
    return d


def validate(d: dict, pair: str, deveval_key: str) -> list[str]:
    """Pre-plot protocol check of every plotted arm's result files (reason_ci.discover matches only seed + budget):
    within a bench group every arm's first pass must share the natives' sampling, seed (0) and thinking setting, its retry
    must be the retry of that first pass, an A@sft arm's sft_digest must equal its checkpoint record's, and DevEval
    must be read under ``deveval_key``. Returns the problems (empty = ok)."""
    import os

    import reason_ci as RC

    bad = []
    if os.environ.get("KVT_DEVEVAL_SCORER_VERSION") != deveval_key:
        bad.append(f"KVT_DEVEVAL_SCORER_VERSION={os.environ.get('KVT_DEVEVAL_SCORER_VERSION')!r}, expected {deveval_key!r}")
    for _, regime, benches in SUPER:
        if regime == "off":
            continue
        for bench in benches:
            e = d.get(f"{pair}/{regime}/{bench}")
            if not e or not e.get("rows"):
                continue
            fm = e.get("first_max_new") or RC.FIRST_MAX_NEW
            found = RC.discover(bench, pair, first_max_new=fm, seed=0)
            ref = (found.get("A") or found.get("B"))
            if ref is None:
                bad.append(f"{bench}: no native A/B files")
                continue
            r0 = ref.first_settings or {}
            for row in e["rows"]:
                f = found.get(row["arm"])
                if f is None:
                    continue
                st = f.first_settings or {}
                for k in ("sampling", "version"):
                    if st.get(k) != r0.get(k):
                        bad.append(f"{bench} {row['arm']}: {k} {st.get(k)} != natives' {r0.get(k)}")
                if st.get("seed", 0) != 0:
                    bad.append(f"{bench} {row['arm']}: seed {st.get('seed')}")
                want_think = regime == "on"
                if "thinking" in st and bool(st["thinking"]) != want_think:
                    bad.append(f"{bench} {row['arm']}: thinking {st['thinking']} in a reasoning-{regime} group")
                if f.retry is not None:
                    rst = RC._header(f.retry).get("settings", {})
                    if int(rst.get("retry_of_max_new", -1)) != int(st.get("max_new", -2)):
                        bad.append(f"{bench} {row['arm']}: retry of {rst.get('retry_of_max_new')} != first {st.get('max_new')}")
                if row["arm"].startswith("A@sft:"):
                    from kvt.sft_small import read_record

                    rec = read_record(row["arm"][len("A@sft:"):])
                    if st.get("sft_digest") != rec.get("digest"):
                        bad.append(f"{bench} {row['arm']}: sft_digest {st.get('sft_digest')} != record {rec.get('digest')}")
    return bad


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ap = argparse.ArgumentParser(prog="tools/plot_1013_p1.py")
    ap.add_argument("--cfgs", required=True, help="cfg JSON {pair: {method: {generic: rc-.., task:<bench>: rc-..}}}")
    ap.add_argument("--pair", default="1.7B-8B")
    ap.add_argument("--examples", type=int, default=None, help="thinking on: first N items (default: common prefix)")
    ap.add_argument("--extra-native", default="4B", help="a third native model drawn left of B native ('' = none)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ft-caption", default=FT_CAPTION, help="caption line of the A + FT (task) bars")
    ap.add_argument("--deveval-scorer", default="deveval-score-v2-clean", help="required DevEval scorer key")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args(argv)
    d = collect(json.loads(Path(a.cfgs).read_text()), a.pair, a.examples)
    problems = validate(d, a.pair, a.deveval_scorer)
    for pr in problems:
        print(f"[plot] VALIDATION: {pr}")
    if problems and not a.no_validate:
        raise SystemExit(f"[plot] {len(problems)} protocol problems (--no-validate to plot anyway)")
    print(f"[plot] DevEval scores read under {a.deveval_scorer}")
    from chance_levels import chance
    A, B = a.pair.split("-")
    X = a.extra_native if a.extra_native not in ("", A, B) else None
    if X:
        collect_extra_native(d, a.pair, X)

    def card(method: str, key: str) -> dict:
        return d.get(f"{a.pair}/card/{method.lower()}/{key}", {})

    def train_note_gen(task: str) -> str:
        """1014 groups: QMSum '<meetings> meetings, <items> items'; DevEval '<files> files / <repos> repos, <items>'."""
        docs = next((card(m, f"task:{task}").get("stage1_docs") for m, _ in METHODS
                     if card(m, f"task:{task}").get("stage1_docs") not in (None, "—")), None)
        items = next((v for m in ("kvlingo", "heterofold") for k, v in (card(m, f"task:{task}").get("task") or {}).items()
                      if k.endswith("_train_items")), None)
        if task == "qmsum":
            parts = [f"{docs} meetings" if docs else None, f"{items} items" if items else None]
        else:
            repos = None
            try:
                from kvt.taskdata import _load

                repos = len({r.get("group") for r in _load(task)["train"] if r.get("group")}) or None
            except Exception:  # noqa: BLE001
                pass
            fr = f"{docs} files" + (f" / {repos} repos" if repos else "") if docs else None
            parts = [fr, f"{items} items" if items else None]
        return "task train: " + ", ".join(p for p in parts if p) if any(parts) else ""

    def train_note(task: str) -> str:
        docs = next((card(m, f"task:{task}").get("stage1_docs") for m, _ in METHODS
                     if card(m, f"task:{task}").get("stage1_docs")), None)
        items = (card("kvlingo", f"task:{task}").get("task") or {}).get("distill_train_items")
        parts = [f"{docs} docs" if docs else None, f"{items} items" if items else None]
        return "task train: " + ", ".join(p for p in parts if p) if any(parts) else ""

    fig, ax = plt.subplots(figsize=(34, 8.5))
    x, ticks, ticklabels, group_mid, seps, super_spans = 0.0, [], [], [], [], []
    ft_seen: set[str] = set()
    hatched_seen = False
    bq_drawn = False
    w, gap = 0.82, 1.6
    for si, (sname, regime, benches) in enumerate(SUPER):
        s0 = x
        for bench in benches:
            e = d.get(f"{a.pair}/{regime}/{bench}")
            if not e or (regime == "gen" and not e.get("rows")):
                continue
            rows = {(r["kind"], r.get("method")): r for r in e["rows"]}
            task = TASK_OF.get(bench)
            bars = [("native", None, f"{A} native", "white", 1.0)]
            bars += [("generic", m, f"{m} generic", c, 1.0) for m, c in METHODS]
            if task:
                bars += [("task", m, f"{m} task", c, TASK_ALPHA) for m, c in METHODS]
            if regime in ("on", "gen"):  # A + FT (task) arms of this benchmark in the cfg JSON (scored or pending)
                fm = ft_methods(e)
                bars += [("ft", m, f"A + {m} (task)", ft_color(m), TASK_ALPHA) for m in fm]  # task-trained: translucent
                ft_seen.update(fm)
            if X:
                bars += [("extra", X, f"{X} native", EXTRA_NATIVE_COLOR, 1.0)]
            bars += [("native", "B", f"{B} native", "black", 1.0)]
            g0 = x
            n = max((rr["acc"].get("n") or 0 for rr in e["rows"] if isinstance(rr.get("acc"), dict)), default=0) or None
            short_n = set()
            for kind, m, lab, color, alpha in bars:
                key = ("native", None) if (kind == "native" and m is None) else (kind, m)
                r = None
                if kind == "native":
                    r = next((rr for rr in e["rows"] if rr["arm"] == ("A" if m is None else "B")), None)
                elif kind == "extra":
                    r = d.get(f"{a.pair}/{regime}/{bench}/extra")
                else:
                    r = rows.get(key)
                if r and isinstance(r.get("acc"), dict):
                    acc = r["acc"]
                    if n and acc.get("n") and acc["n"] < n:  # this arm has fewer scored questions (e.g. screen only)
                        lab = f"{lab} (n={acc['n']})"
                        short_n.add(acc["n"])
                    hatch = FT_HATCH.get(bench) if kind == "ft" else None
                    if hatch:
                        lab = f"{lab} [tiny train]"
                        hatched_seen = True
                    ax.bar(x, acc["est"], width=w, color=color, alpha=alpha, edgecolor="black", linewidth=0.8,
                           zorder=3)
                    if alpha < 1:  # keep the outline fully opaque on the lighter task bars
                        ax.bar(x, acc["est"], width=w, fill=False, edgecolor="black", linewidth=0.8, zorder=4,
                               hatch=hatch)
                    ax.errorbar(x, acc["est"], yerr=[[acc["est"] - acc["lo"]], [acc["hi"] - acc["est"]]],
                                fmt="none", ecolor="black", elinewidth=1.0, capsize=2.5, zorder=5)
                    oc = r.get("outcomes_after")
                    print(f"{bench:28s} {lab:20s} acc={acc['est']:.3f} [{acc['lo']:.3f}, {acc['hi']:.3f}] "
                          f"n={acc.get('n')} clusters={acc.get('clusters')}"
                          + (f" outcomes={oc}" if kind == "ft" and oc else "") + (f" arm={r.get('arm')}" if kind == "ft"
                                                                                  else ""))
                else:
                    txt = "pending"
                    ax.text(x, 0.01, txt, rotation=90, fontsize=6, ha="center", va="bottom", color="#777777")
                ticks.append(x)
                ticklabels.append(lab)
                x += 1.0
            ch = chance(bench, n)
            if ch is not None:  # pure guessing: mean over the scored questions of 1/(their option count)
                ax.hlines(ch, g0 - 0.5, x - 0.5, colors="#b0b0b0", linewidth=2.0, zorder=6)
                print(f"{bench:28s} {'chance':20s} {ch:.3f} (n={n})")
            bq = next((rr for rr in e["rows"] if rr["arm"] == "Bq"), None) if regime == "gen" else None
            if bq and isinstance(bq.get("acc"), dict):  # the decode model WITHOUT the context: the no-context floor
                ax.hlines(bq["acc"]["est"], g0 - 0.5, x - 0.5, colors=BQ_COLOR, linestyles="--", linewidth=1.8,
                          zorder=6)
                bq_drawn = True
                print(f"{bench:28s} {B + ' w/o context':20s} {bq['acc']['est']:.3f} [{bq['acc']['lo']:.3f}, "
                      f"{bq['acc']['hi']:.3f}] n={bq['acc'].get('n')}")
            if regime == "gen":
                cl = next((rr["acc"].get("clusters") for rr in e["rows"] if isinstance(rr.get("acc"), dict)), None)
                label = (f"{pretty(bench)}\nn={n} items, {cl} {e.get('noun', 'documents')}\n{e.get('metric', '')}"
                         if n else pretty(bench))
            else:
                label = f"{pretty(bench)}\nn={n} questions" if n else pretty(bench)
            if short_n:
                label += " (bars marked n=" + "/".join(map(str, sorted(short_n))) + ": fewer)"
            if task:
                note = train_note_gen(task) if regime == "gen" else train_note(task)
                label += f"\n{note}" if note else ""
            group_mid.append(((g0 + x - 1) / 2, label))
            x += gap
        if x == s0:  # nothing of this supergroup has results (e.g. generation before its scoring): no header
            continue
        if super_spans:
            seps.append(s0 - gap / 2 - 0.5)
        super_spans.append((s0 - 0.6, x - gap + 0.4, sname, regime))

    # background by output length: long generated output (reasoning on, code / summary) red, short (letters / options)
    # green; each band runs from separator to separator
    edges = [-1.0] + seps + [x - gap + 0.5]
    for (_s0, _s1, _sname, regime), lo, hi in zip(super_spans, edges[:-1], edges[1:]):
        ax.axvspan(lo, hi, color=LONG_OUT_BG if regime in ("on", "gen") else SHORT_OUT_BG, zorder=0, linewidth=0)
    for sx in seps:
        ax.axvline(sx, color="#444444", linewidth=1.2, linestyle="--", zorder=1)
    for s0, s1, sname, _regime in super_spans:
        ax.text((s0 + s1) / 2, 1.035, sname, ha="center", va="bottom", fontsize=11, fontweight="bold",
                transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, rotation=90, fontsize=7)
    for gx, lab in group_mid:
        ax.text(gx, -0.30, lab, ha="center", va="top", fontsize=8.5, transform=ax.get_xaxis_transform())
    ax.set_xlim(-1, x - gap + 0.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score (accuracy / pass@1 / key-fact recall)")
    ax.yaxis.grid(True, color="#dddddd", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    gen = card("ridge", "generic")
    s2 = card("kvlingo", "generic").get("stage2_seen") or card("heterofold", "generic").get("stage2_seen")
    fig.suptitle(f"{A}→{B} KV-cache transfer: accuracy per benchmark (A = {A} alone, B = {B} alone)",
                 fontsize=14, y=0.995)
    sub = (f"Generic maps: FineWeb-Edu — stage 1: {gen.get('stage1_docs', 200)} train docs × 32,768 tokens "
           f"(+32 selection docs); stage 2 (HeteroFold, KVLingo): up to 1,280 train docs × 1,024 tokens "
           f"(+100 held-out){f'; KVLingo used {s2}' if s2 else ''}.   Reasoning-on n = questions scored so far "
           f"(common prefix of all arms); task-specific maps are trained on each benchmark's own training split.")
    fig.text(0.43, 0.955, sub, ha="center", fontsize=9.5, color="#333333")  # left of the rule box
    if ft_seen:
        fig.text(0.43, 0.94, a.ft_caption, ha="center", fontsize=9.5, color="#333333")
    fig.text(0.995, 0.995, "translucent = task specific, solid = generic\n"
             "green background = short output, red background = long output",
             ha="right", va="top", fontsize=13, fontweight="bold", linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#444444", linewidth=1.2))
    handles = [Patch(facecolor="white", edgecolor="black", label=f"{A} native")]
    handles += [Patch(facecolor=c, edgecolor="black", label=f"{m} (generic)") for m, c in METHODS]
    handles += [Patch(facecolor=c, alpha=TASK_ALPHA, edgecolor="black", label=f"{m} (task-specific)")
                for m, c in METHODS]
    handles += [Patch(facecolor=ft_color(m), alpha=TASK_ALPHA, edgecolor="black",
                      label=f"A + {m} (task, val-selected)")
                for m in sorted(ft_seen, key=lambda m: (FT_ORDER.index(m) if m in FT_ORDER else 99, m))]
    if hatched_seen:
        handles += [Patch(facecolor="white", hatch="//", edgecolor="black", label="FT on a tiny train set (LongBench v2)")]
    if X:
        handles += [Patch(facecolor=EXTRA_NATIVE_COLOR, edgecolor="black", label=f"{X} native")]
    handles += [Patch(facecolor="black", edgecolor="black", label=f"{B} native")]
    from matplotlib.lines import Line2D

    handles += [Line2D([0], [0], color="#b0b0b0", linewidth=2.0, label="chance (uniform guess over each question's options)")]
    if bq_drawn:
        handles += [Line2D([0], [0], color=BQ_COLOR, linestyle="--", linewidth=1.8, label=f"{B} without context")]
    handles += [Patch(facecolor=SHORT_OUT_BG, edgecolor="none", label="short output (reasoning off)"),
                Patch(facecolor=LONG_OUT_BG, edgecolor="none", label="long output (reasoning on, code, summary)")]
    fig.legend(handles=handles, ncol=min(len(handles), 11), loc="upper center",
               bbox_to_anchor=(0.5, 0.925 if ft_seen else 0.94), frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.84, bottom=0.30)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
