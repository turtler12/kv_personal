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

KVLingo only (--kvlingo-only / --no-kvlingo-only, default ON since 2026-10-16): the map-method bars show only KVLingo
(its generic -- or generic v2 -- bar and its task bar); ridge and HeteroFold bars (generic and task) and their legend
entries are hidden, the remaining bars are packed without gaps. Natives, A + FT (task) arms, chance / Bq lines and the
rule box are unchanged. The per-eval table and the printed analysis are not affected.

Generic v2 (2026-10-16, --v2-name/--v2-off/--v2-on): the KVLingo generic bar is replaced by a newer generic map
("generic v2 (<name>)") whose result files live in OTHER roots than the 1013 arms. Its per-item results are read by a
subprocess of this script under --v2-env (KVT_CACHE_ROOT / KVT_REASON_ROOT / KVT_MAPPER_ROOT / KVT_RUNCONFIG_ROOT ...;
the kvt roots are module constants, hence a separate process), on exactly the plotted items of each group (thinking
off: A ∩ B of the 1013 natives; thinking on: the group's first n; generation: every item), with the same clustered
bootstrap (same clusters, seed, resamples) as the other bars. --v2-off = its cfg for evaluate-benchmark rows (rc-..),
--v2-on = its kvt.reason arm cfg (file:<name> or rc-..). --v2-also NAME|OFFCFG|ONCFG adds table-only maps (drawn
nowhere). --v2-table writes the per-eval markdown table (1.7B / 8B / old generic / v2 / task / extra maps, and
v2 − 1.7B paired, cluster-resampled). An arm missing any plotted item is "pending (k/N)".

    python tools/plot_1013_p1.py --cfgs cfgs.json --out p.png --v2-name G2n8 --v2-off rc-55454b9da9ab \\
        --v2-on file:G2n8 --v2-env KVT_CACHE_ROOT=/root/r4/cache --v2-env KVT_REASON_ROOT=/dev/shm/.../reason \\
        --v2-env KVT_MAPPER_ROOT=/root/r4/store/mappers --v2-env KVT_RUNCONFIG_ROOT=/root/r4/store/runconfigs \\
        --v2-also 'G4|rc-5b5b6b1655f9|file:G4' --v2-table table.md

Second generic v2 bar (2026-10-17, --v2b-name/--v2b-off/--v2b-on, optional --v2b-label): another generic map drawn
right of "generic v2 (<v2-name>)", solid in a darker green (V2B_COLOR), legend + slug caption line; its rows come from
the same --v2-env roots and pass the same per-item reconstruction and protocol checks; the table gets its column plus
"<v2b> − 1.7B" and "<v2b> − <v2>" (paired, same resamples).

Reversed-pair bar (2026-10-17, --rev-name/--rev-off/--rev-on/--rev-pair/--rev-env, optional --rev-label): a map of the
OTHER direction (default pair 8B-1.7B: the 8B prefills, the map turns its cache into a 1.7B cache, the 1.7B decodes;
reports/1017_big_to_small.md) drawn as a solid RED bar (REV_COLOR) right of the generic map bars, only in groups where
it has results (partly covered groups: "pending"). Its per-item rows are read by the same dump subprocess under
--rev-env with pair --rev-pair, scored on exactly the plotted items / clusters / resamples of the group, with the same
protocol checks; --rev-json writes its per-group accuracy, paired differences vs the plotted A / B natives and gap
closed sum(rev − A) / sum(B − A). --rev2-* (default pair 1.7B-1.7B) adds a second other-pair map (light red, hatched;
e.g. the SELF control: the 1.7B's own cache + a KL-to-8B adapter, `file:<name>` arms) with the same treatment, plus the
paired rev − rev2 difference per group.

Receiver plots (2026-10-17, --receiver R; reports/1017_receiver_size.md): pair 1.7B-R, bars per group = 1.7B native, the
1.7B→R generic map (--receiver-cfg, default rc-8660e1807241 = the G2n8-sup1k recipe, the same config for every receiver;
thinking off: evaluate-benchmark rows of that cfg, thinking on / generation: kvt.reason arm A->B@<cfg>), R native. No task
maps, FT arms, extra native, v2 or reversed-pair bars; an unreadable / unscored group shows "pending" bars. No --cfgs
needed; --out defaults to plots/1013_p1_accuracy_<R>.png. --receiver-task BENCH=CFG (repeatable) adds that group's 1.7B→R
KVLingo TASK map (kvt.reason arm A->B@CFG, translucent task bar, legend + slug caption line; "pending" until scored).

    python tools/plot_1013_p1.py --receiver 4B

Family-pair receiver plots (2026-10-18, --receiver-pair A-to-B; reports/1018_nonqwen_generic.md): the same three bars for
any source -> receiver pair (e.g. ministral-3B-to-mistral-128B), --receiver-cfg = its generic map. Options for such a
pair (they leave every other plot unchanged): --bench-sub OLD=NEW (repeat) reads another bench name in a group (e.g.
quality_d50q10=quality_d50q10_bos: the BOS-variant evaluate-benchmark rows; zebralogic=zebralogic_cot; labels / chance
from OLD); --bench-n BENCH=N (repeat) scores thinking-on / generation benches on the common first-N items of every arm
(an arm lacking any of them is "pending"; --examples N = the same for every thinking-on bench); --names / --tick-names
(display names of A / B in title + legend / bar labels); --group-note BENCH=TEXT (an extra group-label line);
--header-line TEXT (repeat: protocol declarations under the title); --bcb-scorer KEY (the required BigCodeBench key).
A group without scored rows still shows its n (the first-N set). Wrapper: tools/plot_1018_mistral.py.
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
    "math500": "MATH-500 (math)", "bcb": "BigCodeBench (code)", "zebralogic_cot": "ZebraLogic",
}
SUPER = (
    ("short context · reasoning off", "off", ("hellaswag", "piqa", "arc_challenge")),
    ("short context · reasoning on", "on", ("zebralogic",)),
    ("long context · reasoning off", "off",
     ("quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k")),
    ("long context · reasoning on", "on",
     ("quality_d50q10_think", "contractnli_d50q10_think", "bamboo_paperqa_16k_think", "longhealth_test_think",
      "longbench2_28k_think")),
    ("generation · reasoning off", "gen", ("deveval", "qmsum", "math500", "bcb")),
)
TASK_OF = {"zebralogic": "zebralogic", "quality_d50q10_think": "quality", "contractnli_d50q10_think": "contractnli",
           "bamboo_paperqa_16k_think": "bamboo", "longhealth_test_think": "longhealth",
           "longbench2_28k_think": "longbench2", "deveval": "deveval", "qmsum": "qmsum", "math500": "math500", "bcb": "bcb"}
BQ_COLOR = "#404040"  # generation groups: the decode model without context (Bq), dashed
SHORT_OUT_BG, LONG_OUT_BG = "#e8f5e9", "#fdecea"  # background: short output (reasoning off) / long (reasoning on, gen)
METHODS = (("ridge", "#1f77b4"), ("HeteroFold", "#ff7f0e"), ("KVLingo", "#2ca02c"))
TASK_ALPHA = 0.38
FT_COLORS = {"FT distill-8B": "#e377c2", "FT gold": "#9467bd"}  # A + FT (task): distill pink, gold purple
FT_ORDER = tuple(FT_COLORS)
FT_FALLBACK = "#ddd0ea"
FT_HATCH = {b: "//" for b in ("bamboo_paperqa_16k_think", "longhealth_test_think", "longbench2_28k_think")}  # tiny
FT_EPOCH_SRC = {"deveval": "DevEval repo-CV", "qmsum": "QMSum val", "zebralogic": "ZebraLogic val",
                "quality_d50q10_think": "QuALITY val", "contractnli_d50q10_think": "ContractNLI val",
                "math500": "MATH-500 val", "bcb": "BigCodeBench val"}  # else: fixed E* (FT_HATCH benches)
FT_IDS = {"deveval": "DevEval 12/454", "qmsum": "QMSum 0/1,280", "math500": "MATH-500 14/1,280", "bcb": "BCB 1/564",
          "zebralogic": "ZebraLogic 165/465", "quality_d50q10_think": "QuALITY 0/1,280",
          "contractnli_d50q10_think": "ContractNLI 0/1,280", "bamboo_paperqa_16k_think": "BAMBOO 1/67",
          "longhealth_test_think": "LongHealth 1/160"}
FT_IDS_NOTE = {"longbench2_28k_think": "LongBench v2 FT trains on 12 of 15 task items (map: 13; their looped items differ)"}
GEN_TRAIN_NOTE = {"math500": "task train: 1,280 train / 100 val problems", "bcb": "task train: 564 train / 62 val items"}
BCB_KEY = "bcb-score-v1+env-31ee2bc7f098"  # the BigCodeBench scorer key the plot must read (kvt.gen_bcb.scorer_key())  # unfinished 8B responses dropped from the map's train ids


def _math_key() -> str:
    try:
        from kvt.gen_math500 import scorer_key

        return scorer_key()
    except Exception:  # noqa: BLE001
        return "math500-score-v1"


def ft_caption(drawn: dict[str, set[str]], key: str) -> str:
    """The A + FT (task) caption, built only from the groups that actually draw FT bars (``drawn`` = {bench: methods}),
    so a stage that adds groups adds its own clauses."""
    def names(bs: list[str]) -> str:
        nm = {"math500": "MATH-500", "bcb": "BigCodeBench"}
        return " / ".join(PRETTY.get(b.removesuffix("_think"), nm.get(b, b)).split(" (")[0] for b in bs)

    benches = [b for _, _, bs in SUPER for b in bs if b in drawn] + [b for b in drawn if b not in
                                                                         {x for _, _, bs in SUPER for x in bs}]
    think = [b for b in benches if b in TASK_OF and b not in ("deveval", "qmsum", "math500", "bcb")]
    fixed = [b for b in benches if b in FT_HATCH]
    has_gold = any("FT gold" in drawn[b] for b in benches)
    has_kd = any("FT distill-8B" in drawn[b] for b in benches)
    src: dict[str, list[str]] = {}
    for b in benches:
        if b not in FT_HATCH:
            s_ = FT_EPOCH_SRC.get(b, f"{names([b])} val")
            src.setdefault(s_.rsplit(" ", 1)[1], []).append(s_.rsplit(" ", 1)[0])
    ep = "; ".join(f"{' / '.join(v)} {k}" for k, v in src.items())
    if fixed:
        ep += f"; fixed E* = epoch 3 (modal val pick) on {names(fixed)} (hatched: tiny train / val)"
    lrs = ", ".join(x for x, ok in (("distill 5e-6", has_kd), ("gold 1e-5", has_gold)) if ok)
    l1 = ("A + FT (task) = the 1.7B fully fine-tuned on the task's train split, generating alone; ONE seed-0 sample at the "
          f"group's budgets / items. lr per recipe from DevEval repo-CV, applied unchanged ({lrs}); epoch: {ep}.")
    parts = []
    if has_kd:
        mb = [b for b in ("math500", "bcb") if b in drawn and "FT distill-8B" in drawn[b]]
        notes = ([f"{names(mb)}: full responses at the 4,096 + 16,384 protocol"
                  + (", MATH up to ~6.8k tokens" if "math500" in mb else "")] if mb else []) + (
            ["thinking on: full responses; the task maps train on the first 1,024 trace tokens"] if think else [])
        parts.append("Distill = CE + KL to the 8B on the 8B's FINISHED responses" + (f" ({'; '.join(notes)})" if notes
                                                                                    else ""))
    if has_gold:
        parts.append("gold = CE on gold answers")
    ids = [FT_IDS[b] for b in benches if b in FT_IDS]
    l2 = "; ".join(parts) + (f". FT ids = the map's train ids minus unfinished 8B responses ({', '.join(ids)} dropped)"
                             if has_kd else "") + "."
    notes_ids = [FT_IDS_NOTE[b] for b in benches if b in FT_IDS_NOTE]
    if notes_ids:
        l2 += " " + "; ".join(notes_ids) + "."
    if "deveval" in drawn and len(drawn["deveval"]) > 1:
        l2 += (" On DevEval the bar order between the FT arms at seed 0 is a tie (see the k=4 table in "
               "reports/1015_finetune_vs_transfer.md).")
    nb = [b for b in ("math500", "bcb") if b in drawn]
    l3 = ("Seed-0 natives / maps of the 1013 groups generated on earlier pods (H100 / H200); "
          + (f"{names(nb)} natives / maps and " if nb else "") + "FT arms on the 1015 H200 pod") + (
        f"; all DevEval scored under {key} on one pod" if "deveval" in drawn else "") + (
        f"; BigCodeBench under {BCB_KEY}" if "bcb" in drawn else "") + (
        f"; MATH-500 under {_math_key()}" if "math500" in drawn else "") + "."
    extra = [b for b in ("math500", "bcb") if b in drawn]
    l4 = ("Task maps: one recipe on every bench; supervision = the first <= 1,024 tokens of the 8B's seed-0 response on the "
          "task's train items" + ("; QMSum config T = 512, but every QMSum response is < 512 tokens, so identical to 1,024"
                                  if "qmsum" in drawn else "")
          + (f"; {' and '.join(names([b]) for b in extra)} maps refit at 1,024" if extra else "") + ".")
    import textwrap

    return "\n".join(textwrap.fill(x, width=330) for x in (l1, l2, l3, l4))


REV_COLOR = "#d62728"  # reversed-pair (big->small) map: solid red
REV2_COLOR = "#f4a6a6"  # a second other-pair map (e.g. the SELF control): light red, hatched
V2B_COLOR = "#145a14"  # second generic v2 bar: solid, darker green than KVLingo's #2ca02c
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


_SUB_ORIG: dict[str, str] = {}  # --bench-sub: substituted bench name -> the canonical one (labels, chance)


def pretty(bench: str) -> str:
    bench = _SUB_ORIG.get(bench, bench)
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


def arm_items(bench: str, regime: str, pair: str, arm: str, cfg: str | None = None,
              ids: list[str] | None = None) -> dict:
    """Per-item results of one arm under the CURRENT env roots: {"vals": {item id: 0/1 or score}, "settings": first-pass
    settings (thinking on / gen), "retry_of": the retry file's retry_of_max_new, "retry_pending": out-of-budget first
    passes without a retry row, "error": why the arm is unreadable}. ``arm`` "A" / "B" (natives) or a kvt.reason arm
    (A->B@<cfg>); thinking off reads evaluate-benchmark cache rows of ``cfg`` (natives: "A" / "B"). ``ids`` (generation
    only): score just these items (those the arm has generated), so unscored rows outside them do not block the arm."""
    import reason_ci as RC
    import sweep1013_report as R

    a, b = RC.split_pair(pair)
    if regime == "off":
        try:
            from kvt.analysis import base_bench  # <bench>_bos: the BOS-variant rows of <bench>

            rows = R._s1006().qa_rows(arm if arm in ("A", "B") else cfg, a, b, bench, base_bench(bench) not in R.SHORT)
        except Exception as e:  # noqa: BLE001
            return {"vals": {}, "error": f"{type(e).__name__}: {e}"}
        return {"vals": {i: float(v[0]) for i, v in rows.items()}}
    bm = RC.load_bench(bench)
    fm = bm.max_new if regime == "gen" else RC.FIRST_MAX_NEW
    f = RC.discover(bench, pair, first_max_new=fm, seed=0).get(arm)
    if f is None:
        return {"vals": {}, "error": "no result file"}
    out = {"settings": f.first_settings, "first": str(f.first), "retry": str(f.retry) if f.retry else None,
           "retry_of": RC._header(f.retry).get("settings", {}).get("retry_of_max_new") if f.retry else None}
    if regime == "gen":
        import gen_analyze as GA

        if ids is not None:  # the requested items this arm has generated (the scorers require every requested id)
            from kvt import reason as KR

            have = set(KR.read_results(f.first)) | (set(KR.read_results(f.retry)) if f.retry else set())
            ids = [i for i in ids if i in have]
        try:
            rows = GA.scorer(bench)(f.first, f.retry, ids=ids)
        except KeyError as e:
            return {**out, "vals": {}, "error": str(e.args[0] if e.args else e)}
        out["vals"] = {i: GA.score_of(r) for i, r in rows.items()}
        out["retry_pending"] = sum(1 for r in rows.values() if r["first_outcome"] == "out_of_budget" and not r["retried"])
        return out
    from kvt import reason as KR

    items = bm.load()
    by_id = {it.id: it for it in items}
    first = {i: r for i, r in KR.read_results(f.first, bm, by_id).items() if i in by_id}
    retry = KR.read_results(f.retry, bm, by_id) if f.retry else {}
    merged = KR.merge_retry(first, retry)
    out["vals"] = {i: float(r["correct"]) for i, r in merged.items()}
    out["oob_ids"] = sorted(i for i, r in merged.items() if r["outcome"] == "out_of_budget" and not r["retried"]
                            and first[i]["outcome"] == "out_of_budget")
    return out


def v2_dump(spec_json: str, pair: str, out: str) -> int:
    """Subprocess mode (env = the v2 roots): per-item results of every v2 map on every plotted bench -> JSON."""
    spec = json.loads(spec_json)
    res: dict = {}
    for m in spec:
        slug = None
        try:
            from kvt.runconfig import load_registered

            slug = load_registered(m["off"]).slug()
        except Exception as e:  # noqa: BLE001
            slug = f"(slug unavailable: {type(e).__name__})"
            if str(m["off"]).startswith("file:"):  # a reasoning-store mapper: describe it from its record
                try:
                    from kvt.reason import reason_mapper_path

                    rec = json.loads(reason_mapper_path(m["off"][5:]).with_suffix(".json").read_text())
                    parent = (rec.get("parent_run_config") or {}).get("slug", "")
                    slug = (f"{m['off']}: {rec.get('base', '')}; stage 2 = {parent.split(' · ', 3)[-1] if parent else '?'}"
                            + (f", rank {rec['rank']}" if rec.get("rank") else ""))
                except Exception:  # noqa: BLE001
                    pass
        res[m["name"]] = {"slug": slug, "benches": {}}
        for _, regime, benches in SUPER:
            for bench in benches:
                arm = "A->B@" + m["on"]
                r = arm_items(bench, regime, pair, arm, cfg=m["off"])
                res[m["name"]]["benches"][f"{regime}/{bench}"] = r
                print(f"[v2-dump] {m['name']} {regime}/{bench}: {len(r['vals'])} items"
                      + (f" ({r['error']})" if r.get("error") else ""), flush=True)
    Path(out).write_text(json.dumps(res))
    return 0


def plotted_items(bench: str, regime: str, pair: str, e: dict) -> tuple[list[str], list[str]]:
    """The item ids and bootstrap clusters a group's bars were computed on (the analyzers' own rules: thinking off =
    A ∩ B of the native caches in the analyzer's order; thinking on = the first n of the fixed order; gen = every
    item)."""
    import reason_ci as RC
    import sweep1013_report as R

    if regime == "off":
        S = R._s1006()
        A = arm_items(bench, "off", pair, "A")["vals"]
        B = arm_items(bench, "off", pair, "B")["vals"]
        if bench not in R.SHORT:
            clusters_of = S.doc_clusters([bench])
            ids = [i for i in clusters_of if i in A and i in B]
            return ids, [clusters_of.get(i, i) for i in ids]
        ids = sorted(set(A) & set(B))
        return ids, list(ids)
    items = RC.load_bench(bench).load()
    by_id = {it.id: it for it in items}
    order = [it.id for it in items]
    if regime == "on":
        order = order[:min(RC.FULL_N.get(bench, len(items)), len(items))][:e.get("n") or 0]
    elif e.get("n"):  # gen: every item, or the --bench-n prefix the analyzer scored
        order = order[:e["n"]]
    return order, [RC.item_cluster(bench, by_id[i]) for i in order]


def v2_collect(d: dict, cfgs: dict, pair: str, a: argparse.Namespace) -> dict:
    """Run the v2 dump subprocess under --v2-env, then score every v2 map on each group's plotted items. Returns
    {name: {"slug", "groups": {"<regime>/<bench>": {"acc", "d_vs_A", "n_have", "n", "status", ...}}}} and puts the
    primary map's row into the group's rows as (generic, KVLingo) with label 'generic v2 (<name>)'."""
    import os
    import subprocess
    import tempfile

    import numpy as np
    import reason_ci as RC

    spec = [{"name": a.v2_name, "off": a.v2_off, "on": a.v2_on}]
    if a.v2b_name:
        spec.append({"name": a.v2b_name, "off": a.v2b_off, "on": a.v2b_on})
    for s in a.v2_also:
        n_, off, on = s.split("|")
        spec.append({"name": n_, "off": off, "on": on})
    env = dict(os.environ)
    for kv in a.v2_env:
        k, _, v = kv.partition("=")
        env[k] = v
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp = tf.name
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--v2-dump", json.dumps(spec), "--pair", pair,
                    "--out", tmp, "--cfgs", a.cfgs], env=env, check=True)
    dump = json.loads(Path(tmp).read_text())
    Path(tmp).unlink()
    out: dict = {}
    for m in spec:
        out[m["name"]] = {"slug": dump[m["name"]]["slug"], "groups": {}}
    for _, regime, benches in SUPER:
        for bench in benches:
            e = d.get(f"{pair}/{regime}/{bench}")
            if not e or not e.get("rows"):
                continue
            ids, clusters = plotted_items(bench, regime, pair, e)
            boot = RC.ClusterBoot(clusters, n_boot=RC.N_BOOT, seed=RC.BOOT_SEED)
            rows = {r["arm"]: r for r in e["rows"]}
            vec = {}
            for arm in ("A", "B"):
                vals = arm_items(bench, regime, pair, arm)["vals"]
                if all(i in vals for i in ids):
                    vec[arm] = np.array([vals[i] for i in ids])
            # the reconstructed item list must reproduce the plotted native bars exactly
            for arm in vec:
                st = boot.mean(vec[arm])
                ref = rows.get(arm, {}).get("acc", {})
                if ref and (abs(st.est - ref["est"]) > 1e-9 or abs(st.lo - ref["lo"]) > 1e-9
                            or abs(st.hi - ref["hi"]) > 1e-9 or st.n != ref.get("n")):
                    raise SystemExit(f"[plot] v2: {bench} {arm}: item reconstruction does not reproduce the bar "
                                     f"({st.fmt(False)} n={st.n} vs {ref})")
            for m in spec:
                r = dump[m["name"]]["benches"].get(f"{regime}/{bench}", {})
                vals = r.get("vals", {})
                have = sum(1 for i in ids if i in vals)
                g = {"n": len(ids), "n_have": have, "clusters": boot.G, "settings": r.get("settings"),
                     "retry_of": r.get("retry_of"), "first": r.get("first"), "retry": r.get("retry"),
                     "error": r.get("error")}
                if regime == "on":
                    g["retry_pending"] = sum(1 for i in r.get("oob_ids", []) if i in set(ids))
                elif regime == "gen":
                    g["retry_pending"] = r.get("retry_pending")
                if ids and have == len(ids):
                    v = np.array([vals[i] for i in ids])
                    g["acc"] = boot.mean(v).to_dict()
                    if "A" in vec:
                        g["d_vs_A"] = boot.mean(v - vec["A"]).to_dict()
                    if "B" in vec:
                        g["d_vs_B"] = boot.mean(v - vec["B"]).to_dict()
                    g["status"] = "ok"
                else:
                    g["status"] = f"pending ({have}/{len(ids)} items)"
                out[m["name"]]["groups"][f"{regime}/{bench}"] = g
            p = out[a.v2_name]["groups"][f"{regime}/{bench}"]
            e["old_generic_row"] = next((rr for rr in e["rows"] if rr.get("kind") == "generic"
                                         and rr.get("method") == "KVLingo"), None)
            e["rows"] = [rr for rr in e["rows"] if not (rr.get("kind") == "generic" and rr.get("method") == "KVLingo")]
            if p["status"] == "ok":
                e["rows"].append({"label": f"generic v2 ({a.v2_name})", "arm": f"A->B@{a.v2_on}",
                                  "method": "KVLingo", "kind": "generic", "cfg": a.v2_on, "acc": p["acc"], "v2": True})
            e["v2_status"] = p["status"]
            if a.v2b_name:
                pb = out[a.v2b_name]["groups"][f"{regime}/{bench}"]
                if pb["status"] == "ok":
                    if p["status"] == "ok":  # second v2 vs the first, paired on the same items / resamples
                        va = np.array([dump[a.v2_name]["benches"][f"{regime}/{bench}"]["vals"][i] for i in ids])
                        vb = np.array([dump[a.v2b_name]["benches"][f"{regime}/{bench}"]["vals"][i] for i in ids])
                        pb["d_vs_v2"] = boot.mean(vb - va).to_dict()
                    e["rows"].append({"label": v2b_label(a), "arm": f"A->B@{a.v2b_on}", "method": "KVLingo",
                                      "kind": "generic_v2b", "cfg": a.v2b_on, "acc": pb["acc"], "v2": True})
    return out


def rev_specs(a: argparse.Namespace) -> list[dict]:
    """The other-pair maps to draw (--rev-* solid red, --rev2-* a second one, light red hatched), in bar order."""
    out = []
    for p, color, hatch in (("rev", REV_COLOR, None), ("rev2", REV2_COLOR, "//")):
        name = getattr(a, f"{p}_name")
        if not name:
            continue
        if not (getattr(a, f"{p}_off") and getattr(a, f"{p}_on")):
            raise SystemExit(f"--{p}-name needs --{p}-off and --{p}-on")
        pr = getattr(a, f"{p}_pair")
        out.append({"key": p, "name": name, "off": getattr(a, f"{p}_off"), "on": getattr(a, f"{p}_on"), "pair": pr,
                    "label": getattr(a, f"{p}_label") or f"{pr.split('-')[0]} prefill → {pr.split('-')[1]} decode ({name})",
                    "color": color, "hatch": hatch})
    return out


def rev_collect(d: dict, pair: str, a: argparse.Namespace, rs: dict) -> dict:
    """The reversed-pair map (--rev-*): dump its per-item rows under --rev-env / --rev-pair, score them on each group's
    plotted items (same clusters / resamples as the bars) and add a ("rev", "rev") row where every item is present."""
    import os
    import subprocess
    import tempfile

    import numpy as np
    import reason_ci as RC

    env = dict(os.environ)
    for kv in a.rev_env:
        k, _, v = kv.partition("=")
        env[k] = v
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp = tf.name
    spec = [{"name": rs["name"], "off": rs["off"], "on": rs["on"]}]
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--v2-dump", json.dumps(spec), "--pair", rs["pair"],
                    "--out", tmp, "--cfgs", a.cfgs], env=env, check=True)
    dump = json.loads(Path(tmp).read_text())[rs["name"]]
    Path(tmp).unlink()
    out = {"slug": dump["slug"], "pair": rs["pair"], "label": rs["label"], "groups": {}, "_vals": {}}
    for _, regime, benches in SUPER:
        for bench in benches:
            e = d.get(f"{pair}/{regime}/{bench}")
            r = dump["benches"].get(f"{regime}/{bench}", {})
            vals = r.get("vals", {})
            if not e or not e.get("rows") or not vals:
                continue
            ids, clusters = plotted_items(bench, regime, pair, e)
            boot = RC.ClusterBoot(clusters, n_boot=RC.N_BOOT, seed=RC.BOOT_SEED)
            have = sum(1 for i in ids if i in vals)
            g = {"n": len(ids), "n_have": have, "clusters": boot.G, "settings": r.get("settings"),
                 "retry_of": r.get("retry_of"), "first": r.get("first"), "retry": r.get("retry"), "error": r.get("error")}
            if regime == "on":
                g["retry_pending"] = sum(1 for i in r.get("oob_ids", []) if i in set(ids))
            elif regime == "gen":
                g["retry_pending"] = r.get("retry_pending")
            if ids and have == len(ids):
                v = np.array([vals[i] for i in ids])
                out["_vals"][f"{regime}/{bench}"] = {i: vals[i] for i in ids}
                g["acc"] = boot.mean(v).to_dict()
                nat = {arm: arm_items(bench, regime, pair, arm)["vals"] for arm in ("A", "B")}
                if all(all(i in nat[arm] for i in ids) for arm in nat):
                    va, vb = (np.array([nat[arm][i] for i in ids]) for arm in ("A", "B"))
                    g["A"], g["B"] = boot.mean(va).to_dict(), boot.mean(vb).to_dict()
                    g["d_vs_A"], g["d_vs_B"] = boot.mean(v - va).to_dict(), boot.mean(v - vb).to_dict()
                    g["gap_closed"] = boot.ratio(v - va, vb - va).to_dict()
                g["status"] = "ok"
                e["rows"].append({"label": rs["label"], "arm": f"{rs['pair']}:A->B@{rs['on']}", "method": rs["key"],
                                  "kind": "rev", "cfg": rs["on"], "acc": g["acc"]})
            else:
                g["status"] = f"pending ({have}/{len(ids)} items)"
            e.setdefault("rev_status", {})[rs["key"]] = g["status"]
            out["groups"][f"{regime}/{bench}"] = g
    return out


def v2b_label(a: argparse.Namespace) -> str:
    return a.v2b_label or f"generic v2-b ({a.v2b_name})"


def v2_validate(v2: dict, d: dict, pair: str) -> list[str]:
    """The v2 maps' protocol vs the group's natives (thinking on / gen: sampling, version, seed 0, thinking flag,
    first-pass budget, retry = retry of that first pass, no pending retries)."""
    import reason_ci as RC

    bad = []
    for name, mv in v2.items():
        for key, g in mv["groups"].items():
            if g["status"] != "ok":
                continue
            regime, bench = key.split("/", 1)
            if regime == "off":
                continue
            e = d.get(f"{pair}/{key}") or {}
            fm = e.get("first_max_new") or RC.FIRST_MAX_NEW
            found = RC.discover(bench, pair, first_max_new=fm, seed=0)
            ref = (found.get("A") or found.get("B"))
            r0, st = (ref.first_settings or {}) if ref else {}, g.get("settings") or {}
            for k in ("sampling", "version"):
                if st.get(k) != r0.get(k):
                    bad.append(f"{name} {bench}: {k} {st.get(k)} != natives' {r0.get(k)}")
            if st.get("seed", 0) != 0:
                bad.append(f"{name} {bench}: seed {st.get('seed')}")
            if int(st.get("max_new", -1)) != int(fm):
                bad.append(f"{name} {bench}: first-pass max_new {st.get('max_new')} != {fm}")
            if "thinking" in st and bool(st["thinking"]) != (regime == "on"):
                bad.append(f"{name} {bench}: thinking {st['thinking']} in a reasoning-{regime} group")
            if g.get("retry") and int(g.get("retry_of") or -1) != int(st.get("max_new", -2)):
                bad.append(f"{name} {bench}: retry of {g.get('retry_of')} != first {st.get('max_new')}")
            if g.get("retry_pending"):
                bad.append(f"{name} {bench}: {g['retry_pending']} out-of-budget items without a retry")
    return bad


def v2_table(v2: dict, d: dict, pair: str, primary: str, second: str | None = None) -> str:
    """Per-eval markdown table: accuracy [95% CI] of 1.7B / 8B / old generic / v2 / task (KVLingo) / extra maps,
    and v2 − A paired (same clustered resamples)."""
    import reason_ci as RC

    A, B = pair.split("-")
    extra = [n for n in v2 if n != primary]
    head = (["eval", "n (clusters)", f"{A}", f"{B}", "old generic (KVLingo)", f"generic v2 ({primary})",
             "KVLingo task"] + [f"{n}" for n in extra] + [f"{primary} − {A} (paired)"]
            + ([f"{second} − {A} (paired)", f"{second} − {primary} (paired)"] if second else []))
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def s(st: dict | None) -> str:
        return RC.Stat(**{k: st[k] for k in ("est", "lo", "hi", "n", "clusters")}).fmt(signed=False) if st else "—"

    for sname, regime, benches in SUPER:
        for bench in benches:
            e = d.get(f"{pair}/{regime}/{bench}")
            if not e or not (e.get("rows") or e.get("old_generic_row")):
                continue
            rows = {r["arm"]: r for r in e["rows"]}
            task = next((r for r in e["rows"] if r.get("kind") == "task" and r.get("method") == "KVLingo"), None)
            old = e.get("old_generic_row")
            g = v2[primary]["groups"].get(f"{regime}/{bench}", {})
            n, cl = g.get("n"), g.get("clusters")
            name = {"off": "off", "on": "on", "gen": "gen"}[regime]
            cells = [f"{pretty(bench)} ({name})", f"{n} ({cl})",
                     s(rows.get("A", {}).get("acc")), s(rows.get("B", {}).get("acc")),
                     s(old["acc"]) if old else "—",
                     s(g.get("acc")) if g.get("status") == "ok" else g.get("status", "—"),
                     s(task["acc"]) if task else "—"]
            for x in extra:
                gx = v2[x]["groups"].get(f"{regime}/{bench}", {})
                cells.append(s(gx.get("acc")) if gx.get("status") == "ok" else gx.get("status", "—"))
            def dfmt(st: dict | None) -> str:
                return RC.Stat(**{k: st[k] for k in ("est", "lo", "hi", "n", "clusters")}).fmt() if st else "—"

            cells.append(dfmt(g.get("d_vs_A")))
            if second:
                gb = v2[second]["groups"].get(f"{regime}/{bench}", {})
                cells += [dfmt(gb.get("d_vs_A")), dfmt(gb.get("d_vs_v2"))]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def collect(cfgs: dict, pair: str, examples: int | None, bench_n: dict[str, int] | None = None) -> dict:
    """Score every arm from the raw result files (same code path as tools/sweep1013_report.py). ``bench_n``: thinking-on
    / generation benches scored on their first N items (overrides ``examples``)."""
    import reason_ci as RC
    import sweep1013_report as R

    d: dict = {}
    gmaps = RC.maps_from_cfgs(cfgs, pair, None)
    for _, regime, benches in SUPER:
        for bench in benches:
            if regime == "gen":  # per-item scores (tools/gen_analyze.py); missing results -> status pending, skipped
                try:
                    import gen_analyze as GA

                    d[f"{pair}/gen/{bench}"] = GA.analyze_gen(bench, pair, RC.maps_from_cfgs(cfgs, pair, bench),
                                                              examples=(bench_n or {}).get(bench))
                except Exception as e:  # noqa: BLE001
                    print(f"[plot] {bench}: skipped ({type(e).__name__}: {e})")
                continue
            if regime == "off":
                d[f"{pair}/off/{bench}"] = R.analyze_off(bench, pair, gmaps)
            else:
                maps = RC.maps_from_cfgs(cfgs, pair, bench)
                ex = (bench_n or {}).get(bench, examples)
                if ex is not None:
                    d[f"{pair}/on/{bench}"] = RC.analyze_think(bench, pair, maps, examples=ex)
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


def validate(d: dict, pair: str, deveval_key: str, bcb_key: str = BCB_KEY) -> list[str]:
    """Pre-plot protocol check of every plotted arm's result files (reason_ci.discover matches only seed + budget):
    within a bench group every arm's first pass must share the natives' sampling, seed (0) and thinking setting, its retry
    must be the retry of that first pass, an A@sft arm's sft_digest must equal its checkpoint record's, and DevEval
    must be read under ``deveval_key``. Returns the problems (empty = ok)."""
    import os

    import reason_ci as RC

    bad = []
    if os.environ.get("KVT_DEVEVAL_SCORER_VERSION") != deveval_key:
        bad.append(f"KVT_DEVEVAL_SCORER_VERSION={os.environ.get('KVT_DEVEVAL_SCORER_VERSION')!r}, expected {deveval_key!r}")
    if d.get(f"{pair}/gen/bcb", {}).get("rows"):
        from kvt.gen_bcb import scorer_key

        if scorer_key() != bcb_key:
            bad.append(f"BigCodeBench scorer key {scorer_key()!r}, expected {bcb_key!r}")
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
    ap.add_argument("--cfgs", default=None, help="cfg JSON {pair: {method: {generic: rc-.., task:<bench>: rc-..}}}")
    ap.add_argument("--pair", default="1.7B-8B")
    ap.add_argument("--examples", type=int, default=None, help="thinking on: first N items (default: common prefix)")
    ap.add_argument("--extra-native", default="4B", help="a third native model drawn left of B native ('' = none)")
    ap.add_argument("--out", default=None, help="output PNG (required unless --receiver)")
    ap.add_argument("--receiver", default=None, help="receiver plot: pair 1.7B-R, 1.7B native / generic map / R native")
    ap.add_argument("--receiver-cfg", default="rc-8660e1807241", help="--receiver: the generic map's cfg (every receiver)")
    ap.add_argument("--receiver-name", default="G2n8-sup1k", help="--receiver: the generic map's name in labels")
    ap.add_argument("--receiver-task", action="append", default=[], help="--receiver: BENCH=CFG task map (repeat)")
    ap.add_argument("--receiver-pair", default=None, help="receiver plot of any pair SRC-to-RECV (e.g. ministral-3B-to-"
                    "mistral-128B): SRC native / generic map (--receiver-cfg) / RECV native")
    ap.add_argument("--bench-sub", action="append", default=[], help="--receiver-pair: OLD=NEW reads bench NEW in OLD's "
                    "slot (e.g. quality_d50q10=quality_d50q10_bos; labels / chance from OLD) (repeat)")
    ap.add_argument("--bench-n", action="append", default=[], help="thinking-on / generation BENCH=N: score the common "
                    "first N items (repeat; overrides --examples)")
    ap.add_argument("--drop-bench", action="append", default=[], help="--receiver-pair: leave BENCH out of the plot "
                    "(a group left empty is dropped) (repeat)")
    ap.add_argument("--names", nargs=2, default=None, metavar=("A", "B"), help="display names of A / B (title, legend)")
    ap.add_argument("--tick-names", nargs=2, default=None, metavar=("A", "B"), help="names of A / B in the bar labels")
    ap.add_argument("--group-note", action="append", default=[], help="BENCH=TEXT: an extra group-label line (repeat)")
    ap.add_argument("--header-line", action="append", default=[], help="a protocol line under the title (repeat)")
    ap.add_argument("--bcb-scorer", default=BCB_KEY, help="required BigCodeBench scorer key (kvt.gen_bcb.scorer_key())")
    ap.add_argument("--ft-caption", default=None, help="override the A + FT (task) caption (default: built from the drawn groups)")
    ap.add_argument("--deveval-scorer", default="deveval-score-v2-clean", help="required DevEval scorer key")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--kvlingo-only", action=argparse.BooleanOptionalAction, default=True,
                    help="map-method bars: KVLingo only (generic / generic v2 + task); ridge and HeteroFold hidden")
    ap.add_argument("--v2-name", default=None, help="generic v2: replaces the KVLingo generic bar ('generic v2 (NAME)')")
    ap.add_argument("--v2-off", default=None, help="generic v2: cfg of its evaluate-benchmark rows (rc-<hash>)")
    ap.add_argument("--v2-on", default=None, help="generic v2: kvt.reason arm cfg (file:<name> or rc-<hash>)")
    ap.add_argument("--v2-env", action="append", default=[], help="KEY=VALUE env of the v2 result roots (repeat)")
    ap.add_argument("--v2-also", action="append", default=[], help="table-only map 'NAME|OFFCFG|ONCFG' (repeat)")
    ap.add_argument("--v2b-name", default=None, help="second generic v2 bar (darker green), same --v2-env roots")
    ap.add_argument("--v2b-off", default=None, help="second generic v2: cfg of its evaluate-benchmark rows (rc-<hash>)")
    ap.add_argument("--v2b-on", default=None, help="second generic v2: kvt.reason arm cfg (file:<name> or rc-<hash>)")
    ap.add_argument("--v2b-label", default=None, help="bar / legend label of the second v2 (default 'generic v2-b (NAME)')")
    ap.add_argument("--rev-name", default=None, help="reversed-pair map drawn as a solid red bar (e.g. bigsmall)")
    ap.add_argument("--rev-off", default=None, help="reversed-pair map: cfg of its evaluate-benchmark rows (rc-<hash>)")
    ap.add_argument("--rev-on", default=None, help="reversed-pair map: kvt.reason arm cfg (rc-<hash> or file:<name>)")
    ap.add_argument("--rev-pair", default="8B-1.7B", help="the reversed map's pair (prefill-decode)")
    ap.add_argument("--rev-env", action="append", default=[], help="KEY=VALUE env of the reversed map's result roots")
    ap.add_argument("--rev-label", default=None, help="bar / legend label of the reversed map")
    ap.add_argument("--rev2-name", default=None, help="a second other-pair map (light red, hatched), e.g. a control")
    ap.add_argument("--rev2-off", default=None, help="second other-pair map: evaluate-benchmark cfg (rc-.. or file:..)")
    ap.add_argument("--rev2-on", default=None, help="second other-pair map: kvt.reason arm cfg")
    ap.add_argument("--rev2-pair", default="1.7B-1.7B", help="the second map's pair (prefill-decode)")
    ap.add_argument("--rev2-label", default=None, help="bar / legend label of the second other-pair map")
    ap.add_argument("--rev-json", default=None, help="write the other-pair maps' per-group statistics here")
    ap.add_argument("--v2-table", default=None, help="write the per-eval markdown table here")
    ap.add_argument("--v2-json", default=None, help="write the v2 per-group statistics here")
    ap.add_argument("--v2-dump", default=None, help=argparse.SUPPRESS)  # internal: subprocess mode (spec JSON)
    a = ap.parse_args(argv)
    if a.v2_dump:
        return v2_dump(a.v2_dump, a.pair, a.out)
    fam = a.receiver_pair is not None  # family-pair receiver plot (1018)
    if (a.bench_sub or a.names or a.tick_names or a.group_note or a.header_line or a.drop_bench) and not fam:
        raise SystemExit("--bench-sub / --names / --tick-names / --group-note / --header-line / --drop-bench need "
                         "--receiver-pair")
    if fam:
        import reason_ci as RC

        if a.receiver:
            raise SystemExit("--receiver-pair and --receiver are exclusive")
        _src, a.receiver = RC.split_pair(a.receiver_pair)
        global SUPER
        sub = dict(x.split("=", 1) for x in a.bench_sub)
        known = {b for _, _, bs in SUPER for b in bs}
        if set(sub) - known:
            raise SystemExit(f"--bench-sub: unknown benches {sorted(set(sub) - known)}")
        if set(a.drop_bench) - known:
            raise SystemExit(f"--drop-bench: unknown benches {sorted(set(a.drop_bench) - known)}")
        SUPER = tuple((sn, rg, tuple(sub.get(b, b) for b in bs if b not in a.drop_bench)) for sn, rg, bs in SUPER)
        SUPER = tuple(g for g in SUPER if g[2])
        _SUB_ORIG.update({v: k for k, v in sub.items()})
    bench_n = {k: int(v) for k, v in (x.split("=", 1) for x in a.bench_n)}
    group_note = dict(x.split("=", 1) for x in a.group_note)
    if a.receiver:  # receiver plot: natives + the one generic map only
        if a.v2_name or a.v2b_name or a.v2_also or a.rev_name or a.rev2_name or a.cfgs:
            raise SystemExit("--receiver draws natives + one generic map only (no --cfgs / --v2* / --rev*)")
        a.pair, a.extra_native, a.kvlingo_only = (a.receiver_pair if fam else f"1.7B-{a.receiver}"), "", True
        if fam and not a.out:
            raise SystemExit("--receiver-pair needs --out")
        a.out = a.out or f"plots/1013_p1_accuracy_{a.receiver}.png"
        cfgs = {a.pair: {"kvlingo": {"generic": a.receiver_cfg}}}  # lower case: the card key
        for bt in a.receiver_task:  # task maps, keyed by the short task name (TASK_OF values)
            bn, _, cf = bt.partition("=")
            tk = TASK_OF.get(bn, bn)
            if tk not in TASK_OF.values() or not cf:
                raise SystemExit(f"--receiver-task {bt!r}: want BENCH=CFG with BENCH in {sorted(set(TASK_OF.values()))}")
            cfgs[a.pair]["kvlingo"][f"task:{tk}"] = cf
    elif a.receiver_task:
        raise SystemExit("--receiver-task needs --receiver")
    elif not (a.cfgs and a.out):
        raise SystemExit("--cfgs and --out are required (unless --receiver)")
    else:
        cfgs = json.loads(Path(a.cfgs).read_text())
    d = collect(cfgs, a.pair, a.examples, bench_n)
    v2 = None
    if a.v2_name:
        if not (a.v2_off and a.v2_on):
            raise SystemExit("--v2-name needs --v2-off and --v2-on")
        if a.v2b_name and not (a.v2b_off and a.v2b_on):
            raise SystemExit("--v2b-name needs --v2b-off and --v2b-on")
        v2 = v2_collect(d, json.loads(Path(a.cfgs).read_text()), a.pair, a)
        for name, mv in v2.items():
            for key, g in mv["groups"].items():
                acc = g.get("acc")
                st = f"{acc['est']:.3f} [{acc['lo']:.3f}, {acc['hi']:.3f}]" if acc else ""
                print(f"[v2] {name:6s} {key:34s} {g['status']:22s} {st} n={g['n']} clusters={g['clusters']}"
                      + (f" d_vs_A={g['d_vs_A']['est']:+.3f} [{g['d_vs_A']['lo']:+.3f}, {g['d_vs_A']['hi']:+.3f}]"
                         if g.get("d_vs_A") else ""))
        if a.v2_json:
            Path(a.v2_json).write_text(json.dumps(v2, indent=1))
        if a.v2_table:
            Path(a.v2_table).write_text(v2_table(v2, d, a.pair, a.v2_name, a.v2b_name))
            print(f"[v2] wrote {a.v2_table}")
    revs = {rs["key"]: (rs, rev_collect(d, a.pair, a, rs)) for rs in rev_specs(a)}
    for rs, rv in revs.values():
        for key, g in rv["groups"].items():
            acc = g.get("acc")
            print(f"[{rs['key']}] {rs['name']} {key:34s} {g['status']:22s} "
                  + (f"{acc['est']:.3f} [{acc['lo']:.3f}, {acc['hi']:.3f}] n={g['n']} clusters={g['clusters']}"
                     if acc else "")
                  + "".join(f" {k}={g[k]['est']:+.3f} [{g[k]['lo']:+.3f}, {g[k]['hi']:+.3f}]"
                            for k in ("d_vs_A", "d_vs_B", "gap_closed") if g.get(k)))
    if len(revs) == 2:  # the first other-pair map vs the second, paired on the same items / resamples
        import numpy as np
        import reason_ci as RC

        (r1s, r1), (r2s, r2) = revs["rev"], revs["rev2"]
        for key, g in r1["groups"].items():
            g2 = r2["groups"].get(key)
            if g.get("status") != "ok" or not g2 or g2.get("status") != "ok":
                continue
            regime, bench = key.split("/", 1)
            ids, clusters = plotted_items(bench, regime, a.pair, d[f"{a.pair}/{key}"])
            boot = RC.ClusterBoot(clusters, n_boot=RC.N_BOOT, seed=RC.BOOT_SEED)
            v1, v2_ = (np.array([rv["_vals"][key][i] for i in ids]) for rv in (r1, r2))
            g["d_vs_rev2"] = boot.mean(v1 - v2_).to_dict()
            print(f"[rev] {r1s['name']} - {r2s['name']} {key}: {g['d_vs_rev2']['est']:+.3f} "
                  f"[{g['d_vs_rev2']['lo']:+.3f}, {g['d_vs_rev2']['hi']:+.3f}]")
    if a.rev_json and revs:
        Path(a.rev_json).write_text(json.dumps({k: {kk: vv for kk, vv in rv.items() if kk != "_vals"}
                                                for k, (_rs, rv) in revs.items()}, indent=1))
    rev = revs or None
    problems = validate(d, a.pair, a.deveval_scorer, a.bcb_scorer)
    if v2 is not None:
        problems += v2_validate(v2, d, a.pair)
    for rs, rv in revs.values():
        problems += v2_validate({rs["name"]: rv}, d, a.pair)
    for pr in problems:
        print(f"[plot] VALIDATION: {pr}")
    if problems and not a.no_validate:
        raise SystemExit(f"[plot] {len(problems)} protocol problems (--no-validate to plot anyway)")
    print(f"[plot] DevEval scores read under {a.deveval_scorer}; BigCodeBench under {a.bcb_scorer}")
    from chance_levels import chance
    import reason_ci as RC

    A, B = RC.split_pair(a.pair)
    X = a.extra_native if a.extra_native not in ("", A, B) else None
    if X:
        collect_extra_native(d, a.pair, X)
    tA, tB = a.tick_names or (A, B)  # bar labels
    if a.names:  # title / legend / captions
        A, B = a.names

    shown = tuple((m, c) for m, c in METHODS if not a.kvlingo_only or m == "KVLingo")  # drawn map methods

    def card(method: str, key: str) -> dict:
        return d.get(f"{a.pair}/card/{method.lower()}/{key}", {})

    def train_note_gen(task: str) -> str:
        """1014 groups: QMSum '<meetings> meetings, <items> items'; DevEval '<files> files / <repos> repos, <items>'."""
        docs = next((card(m, f"task:{task}").get("stage1_docs") for m, _ in METHODS
                     if card(m, f"task:{task}").get("stage1_docs") not in (None, "—")), None)
        items = next((v for m in ("kvlingo", "heterofold") for k, v in (card(m, f"task:{task}").get("task") or {}).items()
                      if k.endswith("_train_items")), None)
        if task in GEN_TRAIN_NOTE:  # 1015 builder-2 groups: fixed note (train / val sizes of the task split)
            return GEN_TRAIN_NOTE[task]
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
    ft_drawn: dict[str, set[str]] = {}
    hatched_seen = False
    bq_drawn = False
    w, gap = 0.82, 1.6
    for si, (sname, regime, benches) in enumerate(SUPER):
        s0 = x
        for bench in benches:
            e = d.get(f"{a.pair}/{regime}/{bench}")
            if a.receiver and e is None:  # receiver plots: an unreadable group shows "pending" bars
                e = {"rows": []}
            if not e or (regime == "gen" and not e.get("rows") and not a.receiver):
                continue
            rows = {(r["kind"], r.get("method")): r for r in e["rows"]}
            task = TASK_OF.get(bench)
            bars = [("native", None, f"{tA} native", "white", 1.0)]
            bars += [("generic", m, f"generic v2 ({a.v2_name})" if (v2 is not None and m == "KVLingo")
                      else f"{tA}→{tB} generic ({a.receiver_name})" if a.receiver else f"{m} generic", c, 1.0)
                     for m, c in shown]
            if v2 is not None and a.v2b_name and any(m == "KVLingo" for m, _ in shown):
                i_kv = max(i for i, b_ in enumerate(bars) if b_[0] == "generic" and b_[1] == "KVLingo")
                bars.insert(i_kv + 1, ("generic_v2b", "KVLingo", v2b_label(a), V2B_COLOR, 1.0))
            for rs, _rv in revs.values():  # other-pair maps: only where they have results
                if rs["key"] in (e.get("rev_status") or {}):
                    bars += [("rev", rs["key"], rs["label"], rs["color"], 1.0)]
            rtask = task and a.receiver and f"task:{task}" in cfgs[a.pair]["kvlingo"]  # receiver: --receiver-task only
            if task and (not a.receiver or rtask):
                bars += [("task", m, f"{tA}→{tB} {m} task" if a.receiver else f"{m} task", c, TASK_ALPHA) for m, c in shown]
            if regime in ("on", "gen"):  # A + FT (task) arms of this benchmark in the cfg JSON (scored or pending)
                fm = ft_methods(e)
                bars += [("ft", m, f"A + {m} (task)", ft_color(m), TASK_ALPHA) for m in fm]  # task-trained: translucent
                ft_seen.update(fm)
            if X:
                bars += [("extra", X, f"{X} native", EXTRA_NATIVE_COLOR, 1.0)]
            bars += [("native", "B", f"{tB} native", "black", 1.0)]
            g0 = x
            n = max((rr["acc"].get("n") or 0 for rr in e["rows"] if isinstance(rr.get("acc"), dict)), default=0) or None
            if fam and not n:  # no arm scored yet: the group's item set (thinking off: A ∩ B rows) still labels it
                n = e.get("n") or None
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
                    if kind == "ft":
                        ft_drawn.setdefault(bench, set()).add(m)
                    hatch = FT_HATCH.get(bench) if kind == "ft" else None
                    if kind == "rev":
                        hatch = revs[m][0]["hatch"]
                    if hatch and kind == "ft":
                        lab = f"{lab} [tiny train]"
                        hatched_seen = True
                    ax.bar(x, acc["est"], width=w, color=color, alpha=alpha, edgecolor="black", linewidth=0.8,
                           zorder=3)
                    if alpha < 1 or (kind == "rev" and hatch):  # opaque outline on lighter bars; rev hatch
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
            ch = chance(_SUB_ORIG.get(bench, bench), n)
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
                label = (f"{pretty(bench)}\nn={n} items" + (f", {cl} {e.get('noun', 'documents')}" if cl else "")
                         + f"\n{e.get('metric', '')}" if n else pretty(bench))
            else:
                label = f"{pretty(bench)}\nn={n} questions" if n else pretty(bench)
            if short_n:
                label += " (bars marked n=" + "/".join(map(str, sorted(short_n))) + ": fewer)"
            if task and (not a.receiver or rtask):
                note = train_note_gen(task) if regime == "gen" else train_note(task)
                label += f"\n{note}" if note else ""
            if bench in group_note:
                label += "\n" + group_note[bench]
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
        from matplotlib.transforms import blended_transform_factory  # group labels at a fixed figure height, below
        ax.text(gx, 0.135, lab, ha="center", va="top", fontsize=8.5,  # the longest rotated bar label
                transform=blended_transform_factory(ax.transData, fig.transFigure))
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
    if fam:
        sub = (f"Map bar: the {A}→{B} generic KVLingo map {a.receiver_name} ({a.receiver_cfg}); no task-specific maps.   "
               f"n = items scored per eval (the common item set of all arms; first-n prefix where set).")
    elif a.receiver:
        sub = (f"Map bars: the {A}→{B} generic KVLingo map {a.receiver_name} (the same config for every receiver; "
               f"{'task-specific maps only where named' if a.receiver_task else 'no task-specific maps'}).   "
               f"Reasoning-on n = questions scored (common prefix of all arms).")
    elif a.kvlingo_only:
        gk = ("" if v2 is not None else
              f"Generic KVLingo: FineWeb-Edu — stage 1: {gen.get('stage1_docs', 200)} train docs × 32,768 tokens "
              f"(+32 selection docs); stage 2: up to 1,280 train docs × 1,024 tokens (+100 held-out)"
              f"{f'; used {s2}' if s2 else ''}.   ")
        sub = (f"{gk}Map bars: KVLingo only (ridge / HeteroFold hidden).   Reasoning-on n = questions scored (common "
               f"prefix of all arms); task-specific maps are trained on each benchmark's own training split.")
    elif v2 is None:
        sub = (f"Generic maps: FineWeb-Edu — stage 1: {gen.get('stage1_docs', 200)} train docs × 32,768 tokens "
               f"(+32 selection docs); stage 2 (HeteroFold, KVLingo): up to 1,280 train docs × 1,024 tokens "
               f"(+100 held-out){f'; KVLingo used {s2}' if s2 else ''}.   Reasoning-on n = questions scored so far "
               f"(common prefix of all arms); task-specific maps are trained on each benchmark's own training split.")
    else:
        sub = (f"Generic ridge / HeteroFold: FineWeb-Edu — stage 1: {gen.get('stage1_docs', 200)} train docs × 32,768 "
               f"tokens (+32 selection docs); HeteroFold stage 2: up to 1,280 train docs × 1,024 tokens (+100 held-out)."
               f"   Reasoning-on n = questions scored (common prefix of all arms); task-specific maps are trained on "
               f"each benchmark's own training split.")
    fig.text(0.43, 0.955, sub, ha="center", fontsize=9.5, color="#333333")  # left of the rule box
    y_cap = 0.94
    if a.receiver:
        fig.text(0.43, y_cap, f"{A}→{B} generic ({a.receiver_name}) = {a.receiver_cfg} = "
                 f"{card('kvlingo', 'generic').get('slug') or card('kvlingo', 'generic').get('status', '—')}",
                 ha="center", fontsize=9.5, color="#333333")
        y_cap -= 0.015
        for kd in (k for k in cfgs[a.pair]["kvlingo"] if k.startswith("task:")):
            fig.text(0.43, y_cap, f"{A}→{B} KVLingo task ({kd[5:]}) = {cfgs[a.pair]['kvlingo'][kd]} = "
                     f"{card('kvlingo', kd).get('slug') or card('kvlingo', kd).get('status', '—')}",
                     ha="center", fontsize=9.5, color="#333333")
            y_cap -= 0.015
        for hl in a.header_line:  # --receiver-pair protocol declarations
            fig.text(0.43, y_cap, hl, ha="center", fontsize=9.5, color="#333333")
            y_cap -= 0.015
    if v2 is not None:
        fig.text(0.43, y_cap, f"KVLingo generic v2 ({a.v2_name}) = {v2[a.v2_name]['slug']}", ha="center",
                 fontsize=9.5, color="#333333")
        y_cap -= 0.015
        if a.v2b_name:
            fig.text(0.43, y_cap, f"KVLingo {v2b_label(a)} = {v2[a.v2b_name]['slug']}", ha="center",
                     fontsize=9.5, color="#333333")
            y_cap -= 0.015
    for rs, rv in revs.values():
        fig.text(0.43, y_cap, f"{rs['label']} (pair {rv['pair'].replace('-', '→')}) = {rv['slug']}", ha="center",
                 fontsize=9.5, color=rs["color"] if rs["key"] == "rev" else "#a33")
        y_cap -= 0.015
    if ft_seen:
        cap = a.ft_caption.replace("{key}", a.deveval_scorer) if a.ft_caption else ft_caption(ft_drawn, a.deveval_scorer)
        print("[plot] FT caption:\n" + cap)
        fig.text(0.43, y_cap + 0.007, cap, ha="center", va="top",
                 fontsize=9.5, color="#333333", linespacing=1.4)
        y_cap -= 0.0215 * (cap.count("\n") + 1) + 0.006
    fig.text(0.995, 0.995, "translucent = task specific, solid = generic\n"
             "green background = short output, red background = long output",
             ha="right", va="top", fontsize=13, fontweight="bold", linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#444444", linewidth=1.2))
    handles = [Patch(facecolor="white", edgecolor="black", label=f"{A} native")]
    handles += [Patch(facecolor=c, edgecolor="black", label=(f"KVLingo generic v2 ({a.v2_name})" if (
        v2 is not None and m == "KVLingo") else f"{A}→{B} generic KVLingo ({a.receiver_name})" if a.receiver
        else f"{m} (generic)")) for m, c in shown]
    if v2 is not None and a.v2b_name and any(m == "KVLingo" for m, _ in shown):
        handles += [Patch(facecolor=V2B_COLOR, edgecolor="black", label=f"KVLingo {v2b_label(a)}")]
    for rs, rv in revs.values():
        if rv["groups"]:
            handles += [Patch(facecolor=rs["color"], hatch=rs["hatch"], edgecolor="black", label=rs["label"])]
    handles += [Patch(facecolor=c, alpha=TASK_ALPHA, edgecolor="black", label=f"{A}→{B} {m} (task-specific)"
                      if a.receiver else f"{m} (task-specific)") for m, c in shown if not a.receiver or a.receiver_task]
    handles += [Patch(facecolor=ft_color(m), alpha=TASK_ALPHA, edgecolor="black",
                      label=f"A + {m} (task)")
                for m in sorted(ft_seen, key=lambda m: (FT_ORDER.index(m) if m in FT_ORDER else 99, m))]
    if hatched_seen:
        handles += [Patch(facecolor="white", hatch="//", edgecolor="black", label="FT, tiny train / val (fixed epoch E*)")]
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
               bbox_to_anchor=(0.5, y_cap), frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.035, right=0.995, top=min(0.84, y_cap - 0.095), bottom=0.37)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
