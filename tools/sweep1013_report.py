#!/usr/bin/env python3
"""1013 sweep report (instructions/1013_sweep.md section 8) -> Markdown.

Per pair x regime: one table per benchmark (A, B, Bq, each generic map, each task map on thinking on): accuracy, paired
differences vs A and vs B, gap closed (map - A)/(B - A) where B - A is significant, 95% CIs by bootstrap over whole
documents (patients / papers / puzzles; short QA: items); method vs method; task - generic per method (thinking on);
thinking-on outcome breakdown before / after the out-of-budget retry; ContractNLI confusion + balanced accuracy; per-map
training cards (run config record + mapper metadata ``calib_es_*`` / ``distill_es_*``).

Thinking off reuses the ``tools/sweep1006.py qadelta`` loaders (``qa_rows`` -- cache rows of the CURRENTLY selected
mapper digest -- ``doc_clusters``, ``stratified_delta``); thinking on uses ``tools/reason_ci.py``. Both share one
cluster bootstrap (``reason_ci.ClusterBoot``: fixed seed, 10,000 resamples). Missing arms print "pending".

    python tools/sweep1013_report.py --cfgs cfgs1013.json --out /workspace/lambda_OT/kvt/reports/1013_sweep.md \\
        [--pairs 1.7B-8B 8B-32B] [--examples 100] [--queue-dir /root/q] [--json out.json]

cfg JSON: {"1.7B-8B": {"ridge": {"generic": "rc-..", "task:quality": "rc-.."}, "heterofold": {...}, "kvlingo": {...}}}
(task keys match a benchmark by its first name token: task:quality = quality_d50q10_think). The matched LoRA arms
(instructions/1013_sweep_lora.md) are methods "lora_r<rank>" with cfg "lora:<name>", task keys only:
{"1.7B-8B": {..., "lora_r3": {"task:zebralogic": "lora:lora_r3_task_zebralogic"}, "lora_r32": {...}}} -> rows
"A + LoRA r3 (task)" on thinking-on tables, LoRA contrasts, and a training card read from <name>.lora.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reason_ci as RC  # noqa: E402

SHORT = ("hellaswag", "piqa", "arc_challenge")
OFF_LONG = ("quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k")
CONTRACTNLI_CHOICES = {0: "No", 1: "Yes", 2: "Not mentioned"}  # kvt/benchmarks/contractnli.py ClassLabel order


def _s1006() -> Any:
    """tools/sweep1006.py (its qadelta loaders); imported lazily (it pulls matplotlib via bench_plot)."""
    import sweep1006

    return sweep1006


# ------------------------------------------------------------------------------------------------------ thinking off
def qa_preds(who: str, a: str, b: str, bench: str, split: bool) -> dict:
    """exact_id -> (predicted option index or None, gold label index) for the SAME cache rows ``sweep1006.qa_rows`` reads (natives 'A' /
    'B', or a cfg's currently selected mapper digest + arm label). Needed for confusion matrices only."""
    from kvt import cache as C
    from kvt.analysis import _want, arm_label, parse, sel_digest
    from kvt.registry import resolve

    key = f"{bench}_abcd" if split else bench
    if who in ("A", "B"):
        model = a if who == "A" else b
        path = C.native_cache(model, key).path
        want = _want(key, split, arm="native", model_id=resolve(model).model_id)
    else:
        c = parse(who)
        digest = sel_digest(a, b, c["method"], c["calib"])
        if digest is None:
            return {}
        path = C.transfer_cache(a, b, key).path
        want = _want(key, split, arm=arm_label("A->B(ctx)" if split else "A->B", c["calib"]), mapper_digest=digest)
    rows = json.loads(path.read_text()).values() if path.exists() else []
    out = {}
    for r in rows:
        if all(r["components"].get(k) == v for k, v in want.items()) and r["value"].get("correct") is not None:
            p, lab = r["value"].get("predicted"), r["value"].get("label")
            out[r["components"]["exact_id"]] = (None if p is None else int(p), None if lab is None else int(lab))
    return out


def _safe_rows(S: Any, who: str, a: str, b: str, bench: str, split: bool, notes: list) -> dict:
    try:
        return S.qa_rows(who, a, b, bench, split)
    except Exception as e:  # noqa: BLE001  (unregistered rc, unreadable cache, ...) -> pending
        msg = "run config not registered" if "not registered" in str(e) else f"{type(e).__name__}: {e}"
        if not any(n.startswith(f"{who}:") for n in notes):
            notes.append(f"{who}: {msg}")
        return {}


def analyze_off(bench: str, pair: str, maps: list, *, n_boot: int = RC.N_BOOT, boot_seed: int = RC.BOOT_SEED,
                natives: tuple[str, ...] = ("A", "B", "Bq")) -> dict:
    """Thinking-off benchmark (letters + ctx split for long QA, option text for short QA): the same result dict as
    reason_ci.analyze_think (regime "off"). Paired ids = A ∩ B (natives score every row first); an arm missing any of
    them is "pending (k/N)". Long QA clusters = documents (kvt.analysis.doc_clusters: hash of the row's context;
    LongHealth = the patient record); the _qonly rows share their exact ids with the full rows."""
    from kvt.analysis import BOS_SUFFIX, base_bench

    S = _s1006()
    a, b = RC.split_pair(pair)
    base = base_bench(bench)  # <bench>_bos: the BOS-variant rows (same items / documents as <bench>)
    split = base not in SHORT
    out: dict[str, Any] = {"bench": bench, "pair": f"{a}-{b}", "regime": "off", "status": "ok",
                           "noun": RC.cluster_noun(bench), "rows": [], "pending": [], "notes": [], "n_boot": n_boot,
                           "boot_seed": boot_seed}
    wanted = []
    for nat in natives:
        if nat == "Bq":
            if split:
                wanted.append(("Bq", "Bq", None, "B", f"{base}_qonly" + (BOS_SUFFIX if base != bench else "")))
        else:
            wanted.append((nat, nat, None, nat, bench))
    wanted += [(m.label, m.arm, m, m.cfg, bench) for m in maps]
    rows = {arm: _safe_rows(S, who, a, b, bx, split, out["notes"]) for _l, arm, _m, who, bx in wanted}
    if split:
        try:
            clusters_of = S.doc_clusters([bench])
        except Exception as e:  # noqa: BLE001
            out["status"] = f"pending (document clusters unavailable: {type(e).__name__}: {e})"
            return out
        order = list(clusters_of)
        full_n = len(order)
    else:
        clusters_of = None
        order = sorted(set().union(*[set(r) for r in rows.values()])) if rows else []
        full_n = max((len(r) for r in rows.values()), default=0)
    if rows.get("A") and rows.get("B"):
        ref = set(rows["A"]) & set(rows["B"])
    else:
        ref = set().union(*[set(r) for r in rows.values() if r]) if any(rows.values()) else set()
    ids = [i for i in order if i in ref]
    out.update({"n": len(ids), "full_n": full_n, "screen": False})
    included = {arm for arm, r in rows.items() if r and ids and all(i in r for i in ids)}
    for label, arm, _m, _w, _b in wanted:
        if arm not in included:
            have = sum(1 for i in ids if i in rows.get(arm, {}))
            out["pending"].append({"label": label, "arm": arm, "have": have,
                                   "status": f"pending ({have}/{len(ids)} rows)" if rows.get(arm) else "pending"})
    if not ids or not included:
        out["status"] = "pending"
        return out
    clusters = [clusters_of.get(i, i) for i in ids] if split else list(ids)
    is_cnli = RC.short_bench(bench) == "contractnli"
    arms_in, gold = {}, None
    for label, arm, m, who, bx in wanted:
        if arm in included:
            arms_in[arm] = {"correct": {i: rows[arm][i][0] for i in ids}}
            if is_cnli:
                preds = qa_preds(who, a, b, bx, split)
                name = lambda x: None if x is None else CONTRACTNLI_CHOICES.get(x, str(x))  # noqa: E731
                arms_in[arm]["pred"] = {i: name(preds.get(i, (None, None))[0]) for i in ids}
                if gold is None and all(preds.get(i, (None, None))[1] is not None for i in ids):
                    gold = {i: name(preds[i][1]) for i in ids}
    if is_cnli and gold is None:
        is_cnli = False
        out["notes"].append("confusion: gold labels not found in the cache rows")
    stats = RC.compare(arms_in, ids, clusters, [m for _l, _a, m, _w, _b in wanted if m is not None], n_boot=n_boot,
                       boot_seed=boot_seed, gold=gold if is_cnli else None)
    out.update({k: stats[k] for k in ("clusters", "b_minus_a", "contrasts", "task_vs_generic")})
    for label, arm, m, _w, _b in wanted:
        if arm in included:
            out["rows"].append({"label": label, "arm": arm, "method": m.method if m else None,
                                "kind": m.kind if m else "native", "cfg": m.cfg if m else None, **stats["arms"][arm]})
    return out


def pooled_off(benches: tuple[str, ...], pair: str, maps: list, *, n_boot: int = RC.N_BOOT) -> list[str]:
    """Stratified pooled Δacc (sweep1006.stratified_delta: clusters resampled within each benchmark) vs A and vs B."""
    S = _s1006()
    a, b = RC.split_pair(pair)
    lines = []
    for m in maps:
        cells = []
        for ref in ("A", "B"):
            per = []
            for x in benches:
                split = x not in SHORT
                rc_, rr = _safe_rows(S, m.cfg, a, b, x, split, []), _safe_rows(S, ref, a, b, x, split, [])
                if rc_ and rr:
                    try:
                        cl = S.doc_clusters([x]) if split else None
                    except Exception:  # noqa: BLE001
                        continue
                    per.append((rc_, rr, cl))
            d = S.stratified_delta(per, n_boot=n_boot) if per else (float("nan"),) * 5
            cells.append(RC.Stat(d[0], d[1], d[2]).fmt() + (f" ({len(per)} benches, n={d[3]})" if per else ""))
        lines.append(f"| {m.label} (`{m.cfg}`) | {cells[0]} | {cells[1]} |")
    return lines


# ------------------------------------------------------------------------------------------------------ training cards
def safetensors_metadata(path: Path) -> dict:
    """The mapper artifact's metadata dict (``artifact_json`` -> metadata) from the safetensors header only."""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.get("__metadata__", {}) or {}
    if "artifact_json" in meta:
        return dict(json.loads(meta["artifact_json"]).get("metadata", {}))
    return dict(meta)


def _rc_and_record(cfg: str, a: str, b: str) -> tuple[Any, dict | None, dict]:
    """(RunConfig or None, stored config record or None, raw registry dict)."""
    from kvt import store
    from kvt.runconfig import load_registered, registry_root

    raw = {}
    p = registry_root() / f"{cfg}.json"
    if p.exists():
        raw = json.loads(p.read_text())
    try:
        rc = load_registered(cfg)
    except Exception:  # noqa: BLE001  (e.g. a field this checkout does not know)
        return None, None, raw
    return rc, store.read_run_config(a, b, rc), raw


def _mapper_file(rc: Any, rec: dict | None, a: str, b: str) -> Path | None:
    from kvt import store

    if rec and rec.get("mapper_path"):
        p = Path(rec["mapper_path"])
        if p.exists():
            return p
        p2 = store.MAPPER_ROOT / p.parent.name / p.name  # records keep the writing machine's absolute path
        if p2.exists():
            return p2
    if rc is None:
        return None
    spec = rc.calibration_spec()
    found = store.find(a, b, lam=rc.ridge_lambda, stride=spec.capture_stride, standardize=False,
                       calib_key=spec.key(), method=rc.method, k=None)
    return Path(found.path) if found else None


def _fit_wall(queue_dir: Path | None, cfg: str, pair: str) -> str:
    """Wall time of the queue job '<..cfg..>__fit__<pair>' from qmulti's runner.log START / END lines."""
    if queue_dir is None or not (queue_dir / "runner.log").exists():
        return "—"
    start, wall = {}, None
    pat = re.compile(r"^(\S+) (START|END) gpu\S+ (\S+)")
    for line in (queue_dir / "runner.log").read_text(errors="ignore").splitlines():
        m = pat.match(line)
        if not m or cfg not in m.group(3) or "__fit__" not in m.group(3) or not m.group(3).endswith(pair):
            continue
        t = time.mktime(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ"))
        if m.group(2) == "START":
            start[m.group(3)] = t
        elif m.group(3) in start:
            wall = t - start[m.group(3)]
    if wall is None:
        return "—"
    return f"{wall / 3600:.1f} h" if wall >= 3600 else f"{wall / 60:.0f} min"


_TASK_ROWS: dict[tuple, Any] = {}


def task_stage1_rows(rc: Any, prefill: str) -> int | str:
    """Stage-1 fit rows of a task map (``base.corpus = "task:<bench>"``): the train documents' capture positions at the
    base stride (stride 1 = every train prefill token). ``BaseFit.samples`` is 0 for a task corpus (natural-length
    docs) and nothing stores the count, so it is recounted from the task file with A's tokenizer -- the same documents
    and token cap as ``kvt.task_corpus.select_tokens`` (memoised; '—' if the task data is unavailable here)."""
    base = rc.base
    key = (base.corpus, prefill, base.context_len, base.token_cap, base.stride)
    if key not in _TASK_ROWS:
        try:
            from kvt import task_corpus
            from kvt.registry import load_tokenizer

            docs, _ids, _tot = task_corpus.documents(task_corpus.bench_of_corpus(base.corpus), "train",
                                                     load_tokenizer(prefill), max_tokens=base.context_len,
                                                     token_cap=base.token_cap)
            _TASK_ROWS[key] = sum(len(range(0, len(d), base.stride)) for d in docs)
        except Exception:  # noqa: BLE001  (no task file / tokenizer on this machine)
            _TASK_ROWS[key] = "—"
    return _TASK_ROWS[key]


def lora_card(cfg: str, pair: str, *, queue_dir: Path | None = None, task_bench: str | None = None) -> dict:
    """Card of an A + LoRA (task) arm (cfg "lora:<name>") from its fit record <name>.lora.json (kvt/reason_sft.py task
    mode): selected / stop step (0 = A), KL step 0 -> selected, items used, passes per item, params, wall, GPU."""
    a, b = RC.split_pair(pair)
    name = cfg[len("lora:"):]
    card: dict[str, Any] = {"cfg": cfg, "pair": f"{a}-{b}", "status": "ok", "lora": True}
    rec = RC.lora_record(name)
    if rec is None:
        return {**card, "status": "pending (no LoRA fit record)"}
    args = rec.get("args", {})
    best, stop = int(rec.get("es_best_step", -1)), int(rec.get("es_stop_step", -1))
    per_step = int(rec.get("es_items_per_step") or args.get("eff_batch") or 1)
    card.update({
        "slug": (f"A + LoRA r{args.get('rank')} (alpha {args.get('alpha')}) on q/k/v/o/gate/up/down · "
                 f"{rec.get('n_params', 0):,} params · traces T{args.get('trace_tokens')} · steps{args.get('steps')}x"
                 f"{args.get('eff_batch')} lr {args.get('lr')} {args.get('lr_schedule')} · stop:early(p"
                 f"{args.get('es_patience')},every{args.get('eval_every')}) · matched to KVLingo task config"),
        "run_hash": rec.get("task_config_run_hash", "—"), "stage1_docs": "—", "stage1_rows": "—", "es": "lora",
        "selected_step": best, "stop_step": stop, "stage2_seen": stop * per_step if stop >= 0 else "—",
        "stage2_selected_seen": best * per_step, "kl_step0": rec.get("kl_step0"), "kl_selected": rec.get("kl_selected"),
        "stage1_only": False, "selected_A": rec.get("selected_step_0") == "A" or best == 0,
        "n_params": rec.get("n_params"), "fit_device": f"{args.get('device', '—')} ({rec.get('gpu', '?')})",
        "git_commit": (rec.get("git_commit") or "")[:8], "smoke": rec.get("smoke"),
        "peak_gpu_gb": rec.get("peak_gpu_gb"), "s_per_step": rec.get("s_per_step")})
    w = rec.get("wall_s")
    card["wall"] = (f"{w / 3600:.1f} h" if w >= 3600 else f"{w / 60:.0f} min") if isinstance(w, (int, float)) else \
        _fit_wall(queue_dir, name, f"{a}-{b}")
    key = task_bench or rec.get("task")
    if key is not None:
        card["task"] = {"bench": key, "tiny": RC.short_bench(key) in RC.TINY_TASK,
                        "train_items": rec.get("train_items_used"), "val_items": rec.get("val_items_used"),
                        "passes_per_item_cap": round(float(rec.get("passes_per_item_cap") or 0), 2),
                        "n_params": rec.get("n_params")}
    return card


def training_card(cfg: str, pair: str, *, queue_dir: Path | None = None, task_bench: str | None = None) -> dict:
    """One map's card: slug, run hash, stage-1 docs/rows, stage-2 docs/items seen, selected / stop step, KL at step 0 vs
    selected, wall time, fit device (+ task-map extras). Fields that are not recorded print '—'. A "lora:<name>" cfg
    gets :func:`lora_card`."""
    if cfg.startswith("lora:"):
        return lora_card(cfg, pair, queue_dir=queue_dir, task_bench=task_bench)
    a, b = RC.split_pair(pair)
    card: dict[str, Any] = {"cfg": cfg, "pair": f"{a}-{b}", "status": "ok"}
    try:
        rc, rec, raw = _rc_and_record(cfg, a, b)
    except Exception as e:  # noqa: BLE001
        return {**card, "status": f"pending ({type(e).__name__}: {e})"}
    if rc is None and not raw:
        return {**card, "status": "pending (run config not registered)"}
    card["slug"] = rc.slug() if rc is not None else raw.get("slug", "—")
    card["run_hash"] = rc.run_hash() if rc is not None else raw.get("run_hash", "—")
    base = (rc.base if rc is not None else None)
    learned = rc.learned if rc is not None else None
    card["stage1_docs"] = base.n_train if base else "—"
    card["stage1_rows"] = base.samples if base else "—"
    if base is not None and str(getattr(base, "corpus", "")).startswith("task:"):
        card["stage1_rows"] = task_stage1_rows(rc, a)  # samples == 0 for a task corpus: count the real rows
    if rec is None:
        card["status"] = "pending (no fit record for this pair)"
    else:
        card["fit_device"] = f"{rec.get('fit_device', '—')} ({rec.get('gpu', '?')})"
        card["selected_k"] = rec.get("selected_k")
        card["git_commit"] = (rec.get("git_commit") or "")[:8]
    meta: dict = {}
    try:
        f = _mapper_file(rc, rec, a, b) if rc is not None or rec else None
        if f is not None:
            meta = safetensors_metadata(f)
    except Exception as e:  # noqa: BLE001
        card["notes"] = f"metadata unreadable: {type(e).__name__}"
    for key in ("stage1_rows", "train_rows", "calibration_rows", "fit_rows"):
        if key in meta:
            card["stage1_rows"] = meta[key]
            break
    prefixes = sorted({m.group(1) for k in meta for m in [re.match(r"^(\w+?)_es_best_step$", k)] if m})
    if prefixes:
        p = prefixes[0]
        best, stop = int(meta[f"{p}_es_best_step"]), int(meta.get(f"{p}_es_stop_step", -1))
        per_step = 1
        if f"{p}_es_items_per_step" in meta:
            per_step = int(meta[f"{p}_es_items_per_step"])
        elif learned is not None and hasattr(learned, "eff_batch"):
            per_step = int(learned.eff_batch)  # KVLingo: one optimizer step = eff_batch documents
        curve = {int(k): float(v) for k, v in json.loads(meta.get(f"{p}_es_curve", "{}")).items()}
        card.update({"es": p, "selected_step": best, "stop_step": stop,
                     "stage2_seen": stop * per_step if stop >= 0 else "—",
                     "stage2_selected_seen": best * per_step,
                     "kl_step0": curve.get(0), "kl_selected": curve.get(best),
                     "stage1_only": best == 0})
        if p == "calib":  # HeteroFold: "stop" = the last SCORED check (selection after training to the cap)
            card["last_check_only"] = True
            card["budget_steps"] = meta.get("calib_es_budget_steps")
    elif learned is None and rc is not None:
        card["es"] = "none (closed form)"
    card["wall"] = _fit_wall(queue_dir, cfg, f"{a}-{b}")
    if task_bench is not None:
        extras = {k: v for k, v in meta.items() if re.search(r"(train|val)_items|passes|items_seen|n_items", k)}
        card["task"] = {"bench": task_bench, "tiny": RC.short_bench(task_bench) in RC.TINY_TASK, **extras}
    return card


def _fmt_kl(v: Any) -> str:
    return f"{v:.4f}" if isinstance(v, float) else "—"


def card_table(cards: list[tuple[str, dict]]) -> list[str]:
    hdr = ("| map | slug | run hash | stage-1 docs / rows | stage-2 seen at stop (HeteroFold: last scored check) | "
           "selected step (docs/items) | stop step | KL step 0 → selected | wall | fit device |")
    out = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for label, c in cards:
        if c["status"].startswith("pending") and "slug" not in c:
            out.append(f"| {label} (`{c['cfg']}`) | {c['status']} |" + " |" * 8)
            continue
        flag = " — **stage 1 only**" if c.get("stage1_only") else " — **selected step 0 = A**" if c.get("selected_A") \
            else ""
        sel = f"{c['selected_step']} ({c['stage2_selected_seen']})" if "selected_step" in c else c.get("es", "—")
        seen, stop = c.get("stage2_seen", "—"), c.get("stop_step", "—")
        if c.get("last_check_only"):  # HeteroFold trains every layer to the cap, then scores whole-map checkpoints
            cap = c.get("budget_steps")
            seen = (f"{seen} = last scored check (per-layer steps); every layer trains the full cap"
                    + (f" ({cap})" if cap not in (None, "") else ""))
            stop = f"{stop} (last scored check, per-layer steps)"
        out.append(f"| {label} | {c.get('slug', '—')} | `{c.get('run_hash', '—')}` | {c.get('stage1_docs', '—')} / "
                   f"{c.get('stage1_rows', '—')} | {seen} | {sel}{flag} | "
                   f"{stop} | {_fmt_kl(c.get('kl_step0'))} → {_fmt_kl(c.get('kl_selected'))} | "
                   f"{c.get('wall', '—')} | {c.get('fit_device', c['status'])} |")
    return out


# ------------------------------------------------------------------------------------------------------ report
def _sum_line(res: dict) -> str:
    if res["status"] != "ok":
        return f"{res['bench']}: {res['status']}"
    bma = RC.Stat(**{k: res["b_minus_a"][k] for k in ("est", "lo", "hi")})
    parts = [f"B − A {bma.fmt()}" + ("" if bma.sig else " (no headroom)")]
    for r in res["rows"]:
        if r["arm"].startswith(("A->B@", "A@lora:")) and r.get("d_vs_A"):
            d = RC.Stat(**{k: r["d_vs_A"][k] for k in ("est", "lo", "hi")})
            verdict = "beats A" if d.lo > 0 else "below A" if d.hi < 0 else "tie with A"
            parts.append(f"{r['label']} {d.est:+.3f} ({verdict})")
    for c in res.get("lora_contrasts", []):  # task map - LoRA: descriptive (a number with its CI; ties are ties)
        if " task − " in c["label"]:
            d = RC.Stat(**{k: c["stat"][k] for k in ("est", "lo", "hi")})
            parts.append(f"{c['label']} {d.est:+.3f} ({'tie' if not d.sig else 'CI excludes 0'})")
    parts += [f"{p['label']}: {p['status']}" for p in res.get("pending", []) if p["status"].startswith("selected step 0")]
    return f"{res['bench']} ({RC.n_label(res)}): " + "; ".join(parts)


def build_report(cfgs: dict, pairs: list[str], *, think: tuple[str, ...], short: tuple[str, ...],
                 long: tuple[str, ...], examples: int | None, n_boot: int, boot_seed: int,
                 queue_dir: Path | None, src: str = "") -> tuple[str, dict]:
    body: list[str] = []
    summary: list[str] = []
    dump: dict[str, Any] = {}
    for pair in pairs:
        a, b = RC.split_pair(pair)
        body += [f"## {a}→{b}", ""]
        summary.append(f"**{a}→{b}**")
        gmaps = RC.maps_from_cfgs(cfgs, pair, None)
        # ---- thinking off
        body += [f"### {a}→{b}: thinking off", ""]
        for x in short + long:
            res = analyze_off(x, pair, gmaps, n_boot=n_boot, boot_seed=boot_seed)
            dump[f"{pair}/off/{x}"] = res
            body += RC.render(res)
            summary.append(f"- off · {_sum_line(res)}")
        for title, benches in (("short QA", short), ("long QA", long)):
            if gmaps and benches:
                body += [f"#### {a}→{b}, thinking off: {title} pooled (stratified by benchmark)", "",
                         "| map | Δ vs A [95% CI] | Δ vs B [95% CI] |", "|---|---|---|"]
                body += pooled_off(benches, pair, gmaps, n_boot=n_boot) + [""]
        # ---- thinking on
        body += [f"### {a}→{b}: thinking on", ""]
        for x in think:
            maps = RC.maps_from_cfgs(cfgs, pair, x)
            res = RC.analyze_think(x, pair, maps, examples=examples, n_boot=n_boot, boot_seed=boot_seed)
            dump[f"{pair}/on/{x}"] = res
            body += RC.render(res)
            summary.append(f"- on · {_sum_line(res)}")
        # ---- training cards
        body += [f"### {a}→{b}: training cards", ""]
        cards = []
        block = next((v for k, v in cfgs.items() if RC.split_pair(k) == (a, b)), {}) or {}
        for method, kinds in block.items():
            for kind, cfg in (kinds or {}).items():
                if cfg:
                    task = kind.split(":", 1)[1] if kind.startswith("task:") else None
                    c = training_card(cfg, pair, queue_dir=queue_dir, task_bench=task)
                    cards.append((f"{RC.norm_method(method)} {kind}", c))
                    dump[f"{pair}/card/{method}/{kind}"] = c
        body += card_table(cards) + [""]
        tasks = [(lab, c) for lab, c in cards if c.get("task")]
        if tasks:
            body += ["Task maps and A + LoRA (task) arms: training / val items, passes per item (from the mapper metadata "
                     "/ the LoRA fit record where recorded); tiny-data flags per sweep §3.2 (2–4 val documents: early "
                     "stopping is weak for every arm).", "", "| map | benchmark | recorded | tiny data |",
                     "|---|---|---|---|"]
            for lab, c in tasks:
                t = dict(c["task"])
                bench, tiny = t.pop("bench"), t.pop("tiny")
                rec = ", ".join(f"{k}={v}" for k, v in t.items()) or "—"
                body.append(f"| {lab} | {bench} | {rec} | {'**tiny** (flag)' if tiny else ''} |")
            body.append("")
        summary.append("")
    head = ["# 1013 sweep — generic vs task-specific KV maps", "",
            f"_Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by `tools/sweep1013_report.py`"
            + (f" from `{src}`" if src else "") + f". 95% CIs: {n_boot:,} bootstrap resamples of whole documents "
            f"(patients / papers / puzzles; short QA: items), seed {boot_seed}; paired on identical questions; "
            "* = CI excludes 0; differences inside the CI are ties. Thinking-on first-pass numbers are labelled "
            "\"n=100 (screen)\". One training seed (measured seed noise on comparable maps ≈ ±1.5 points on QA). "
            "Do not compare with older runs (different recipe and eval sets)._", "",
            "## Summary (auto-generated; Δ vs A of each map and A + LoRA arm, verdict by CI; task map − LoRA is "
            "descriptive)", ""]
    return "\n".join(head + summary + body) + "\n", dump


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/sweep1013_report.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--cfgs", required=True, help="cfg JSON {pair: {method: {generic: rc-.., task:<bench>: rc-..}}}")
    ap.add_argument("--out", required=True, help="Markdown output path")
    ap.add_argument("--pairs", nargs="*", default=None, help="default: every pair in the cfg JSON")
    ap.add_argument("--think", nargs="*", default=list(RC.THINK_BENCHES))
    ap.add_argument("--short", nargs="*", default=list(SHORT))
    ap.add_argument("--long", nargs="*", default=list(OFF_LONG))
    ap.add_argument("--examples", type=int, default=None, help="thinking on: first N items (default: common prefix)")
    ap.add_argument("--n-boot", type=int, default=RC.N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=RC.BOOT_SEED)
    ap.add_argument("--queue-dir", default=os.environ.get("KVT_QUEUE_DIR"), help="qmulti dir (fit wall times)")
    ap.add_argument("--json", help="also dump every number as JSON")
    a = ap.parse_args(argv)
    cfgs = json.loads(Path(a.cfgs).read_text())
    pairs = a.pairs or list(cfgs)
    md, dump = build_report(cfgs, pairs, think=tuple(a.think), short=tuple(a.short), long=tuple(a.long),
                            examples=a.examples, n_boot=a.n_boot, boot_seed=a.boot_seed,
                            queue_dir=Path(a.queue_dir) if a.queue_dir else None, src=a.cfgs)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(dump, indent=1, default=str))
    print(f"wrote {out} ({len(md.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
