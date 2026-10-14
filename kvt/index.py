"""Index of every stored mapper and eval result, with the FULL typed config each was computed with.

    python -m kvt.index build [--history <queue jobs files>...] [--out $KVT_MAPPER_ROOT/../index]

Writes ``mappers.jsonl`` (one row per selection file = one fitted run), ``results.jsonl`` (one row per
(pair, benchmark, mapper digest, arm) eval result set) and a human-readable ``INDEX.md``.

Where each mapper's config comes from, in order of trust:
  1. ``<selection>.config.json`` written by `kvt learn` since 2026-10-08 (kvt/runconfig.py);
  2. the campaign queue history (``--history`` job files: every `kvt learn` command ever queued), resolved with
     the same code `kvt learn` uses -> exact (method, calibration preset, flags);
  3. a registered calibration preset with the run's key (closed-form methods only: no learned stage to infer).
Mappers matching none of these are listed as ``unknown-config``.

Status of a mapper (``status``): ``current``; ``legacy-v1-doc-order`` (learned stage drawn with the pre-10-07 doc
order -- decided from the fit's completion time in the queue done files vs DOC_ORDER_CUTOFF; a re-fit would differ
under the same key); ``doc-order-uncertain`` (no fit time, or within GRACE_HOURS of the cutoff);
``ambiguous-config`` (the history holds two different configs for this key); ``unknown-config``; ``archived``.

    python -m kvt.index backfill [--apply]   # write <selection>.config.json records from queue history
    python -m kvt.index archive [--apply]    # MOVE stale mappers / superseded eval rows to _archive (dry run first)
Result sets whose digest matches no current selection are ``superseded`` (their mapper was re-fit/overwritten).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

SEL = re.compile(r"selection-l([0-9.e-]+)-s(\d+)-std([01])-([0-9a-f]{12})(?:-([a-z_]+))?\.json$")


def _history_configs(files: list[str]) -> dict[tuple[str, str, str], dict]:
    """(pair 'A->B', method, calib_key) -> config dict (+ legacy ids, command) from queued `kvt learn` lines."""
    from .runconfig import from_learn_args

    out: dict[tuple[str, str, str], dict] = {}
    for f in files:
        for line in Path(f).read_text(errors="ignore").splitlines():
            line = line.removeprefix("#HOLD ")
            parts = line.split("\t", 2)
            if len(parts) < 3 or "kvt learn" not in parts[2]:
                continue
            jid, cmd = parts[0], parts[2]
            tail = cmd[cmd.index("kvt learn") + len("kvt learn"):]
            tail = re.split(r"&&|;|\|\|", tail)[0]  # chained commands: keep only the learn part
            toks = shlex.split(tail)
            try:
                a, b = toks[toks.index("--prefill") + 1], toks[toks.index("--decode") + 1]
                method = toks[toks.index("--map-method") + 1] if "--map-method" in toks else "ridge"
                calib = toks[toks.index("--calibration") + 1] if "--calibration" in toks else "fineweb-1k"
            except (ValueError, IndexError):
                continue
            drop = {"--prefill", "--decode", "--map-method", "--calibration", "--fit-device"}
            flags = [t for i, t in enumerate(toks) if t not in drop and not (i and toks[i - 1] in drop)]
            try:
                rc = from_learn_args(method, calib, flags, legacy_id=jid.split("__")[0])
            except (Exception, SystemExit) as e:  # removed presets (e.g. pooled evalmatched-longqa), bad flags
                out.setdefault((f"{a}->{b}", method, f"unresolved:{calib}"),
                               {"error": repr(e)[:200], "calibration_preset": calib, "legacy_ids": [jid]})
                continue
            key = (f"{a}->{b}", method, rc.calib_key())
            row = out.setdefault(key, {**rc.to_dict(), "calibration_preset": calib, "flags": flags,
                                       "legacy_ids": [], "fit_job_ids": [], "fit_device": None,
                                       "all_run_hashes": []})
            row["legacy_ids"] = sorted(set(row["legacy_ids"]) | {jid.split("__")[0]})
            row["fit_job_ids"] = sorted(set(row["fit_job_ids"]) | {jid})
            row["all_run_hashes"] = sorted(set(row["all_run_hashes"]) | {rc.run_hash()})
            if "--fit-device" in toks:
                row["fit_device"] = toks[toks.index("--fit-device") + 1]
    return out


# Code changes that altered WHICH documents a learned stage uses without changing the store key (UTC; commit times
# b4b6abcd = KVLingo distillation docs drawn held-out-first / disjoint by identity, db99f09e = HeteroFold
# calibration held-out block first). A fit that finished before the cutoff ran the old order; within GRACE after it
# the node may not have pulled the new code yet -> "uncertain". A "-v<N>" store tag forced a post-change refit.
DOC_ORDER_CUTOFF = {"ridge_distill": "2026-10-07T04:48:03Z", "heterofold": "2026-10-07T13:44:25Z"}
GRACE_HOURS = 2


def _done_times(files: list[str]) -> dict[str, str]:
    """job id -> latest successful (rc 0) completion time from queue done files."""
    out: dict[str, str] = {}
    for f in files:
        for line in Path(f).read_text(errors="ignore").splitlines():
            p = line.split("\t")
            if len(p) > 2 and p[1] == "0" and p[2] > out.get(p[0], ""):
                out[p[0]] = p[2]
    return out


def _doc_order(cfg: dict, method: str, pair: str, done: dict[str, str]) -> str:
    """'current' | 'v1' | 'uncertain' for a learned-stage run (closed-form runs are always 'current')."""
    import re
    from datetime import datetime, timedelta

    if not cfg.get("learned") or method not in DOC_ORDER_CUTOFF:
        return "current"
    if re.search(r"(^|-)v\d+($|-)", cfg.get("store_tag") or ""):
        return "current"
    times = [done[j] for j in cfg.get("fit_job_ids", []) if j in done and j.endswith("__" + pair.replace("->", "-"))]
    if not times:
        return "uncertain"
    t = datetime.strptime(min(times), "%Y-%m-%dT%H:%M:%SZ")
    cut = datetime.strptime(DOC_ORDER_CUTOFF[method], "%Y-%m-%dT%H:%M:%SZ")
    if t < cut:
        return "v1"
    return "uncertain" if t < cut + timedelta(hours=GRACE_HOURS) else "current"


def _preset_configs() -> dict[tuple[str, str, bool], dict]:
    """(method, calib_key) -> config for closed-form runs of every REGISTERED preset."""
    from .calibration import CALIBRATIONS
    from .runconfig import from_learn_args

    out = {}
    for name in list(CALIBRATIONS):
        # (method, learned stage present?) -> the default flags that produce it. The selection file says whether the
        # stored mapper went through its learned stage ("calibrated" / "distilled"), which picks the variant.
        for method, learned, flags in (("ridge", False, []), ("rwridge", False, []),
                                       ("heterofold", False, ["--no-calibrate"]), ("heterofold", True, []),
                                       ("ridge_distill", False, ["--no-calibrate"]), ("ridge_distill", True, [])):
            try:
                rc = from_learn_args(method, name, flags)
            except Exception:
                continue
            out.setdefault((method, rc.calib_key(), learned), {**rc.to_dict(), "calibration_preset": name,
                                                                "inferred_from": "registered preset + default flags"})
    return out


def build(mapper_root: Path, cache_root: Path, history: list[str], out_dir: Path,
          done_files: list[str] | None = None) -> dict[str, int]:
    hist = _history_configs(history)
    done = _done_times(done_files or [])
    presets = _preset_configs()
    mappers: list[dict[str, Any]] = []
    current_digests: set[str] = set()
    for pair_dir in sorted(p for p in mapper_root.iterdir() if p.is_dir() and "-to-" in p.name):
        a, b = pair_dir.name.split("-to-")
        pair = f"{a}->{b}"
        for sel in sorted(pair_dir.rglob("selection-*.json")):
            if sel.name.endswith(".config.json"):
                continue
            m = SEL.search(sel.name)
            if not m:
                continue
            lam, stride, std, key, method = float(m[1]), int(m[2]), m[3] == "1", m[4], m[5] or "ridge"
            try:
                js = json.loads(sel.read_text())
            except (OSError, json.JSONDecodeError):
                js = {}
            digest = js.get("selected_digest") or ""
            side = sel.with_name(sel.stem + ".config.json")
            cfg, source = None, ""
            if side.exists():
                cfg, source = json.loads(side.read_text()), "sidecar"
            elif (pair, method, key) in hist:
                cfg, source = hist[(pair, method, key)], "queue history"
            elif (method, key, bool(js.get("calibrated") or js.get("distilled"))) in presets:
                cfg = presets[(method, key, bool(js.get("calibrated") or js.get("distilled")))]
                source = "registered preset + default flags (inferred)"
            archived = "_archive" in sel.parts
            if cfg is not None and source == "sidecar":  # the record's own classification (set at fit / backfill)
                order = cfg.get("doc_order") or ("v1" if cfg.get("legacy_v1_doc_order") else "current")
            else:
                order = _doc_order(cfg, method, pair, done) if cfg is not None else "current"
            if cfg is not None and source == "queue history":
                cfg = {**cfg, "legacy_v1_doc_order": order == "v1", "doc_order": order}
            status = ("archived" if archived else "unknown-config" if cfg is None else
                      "ambiguous-config" if len((cfg or {}).get("all_run_hashes", [])) > 1 else
                      "legacy-v1-doc-order" if order == "v1" else
                      "doc-order-uncertain" if order == "uncertain" else "current")
            if status == "current":
                current_digests.add(digest)
            mappers.append({"pair": pair, "method": method, "lambda": lam, "stride": stride, "standardize": std,
                            "calib_key": key, "selected_k": js.get("selected_k"), "digest": digest,
                            "selection_file": str(sel), "status": status, "config_source": source,
                            "slug": (cfg or {}).get("slug", ""), "legacy_ids": (cfg or {}).get("legacy_ids", []),
                            "config": cfg})
    # ---- eval results: (pair, benchmark, digest, arm) -> (n, correct sum). Per-file aggregates are memoised by
    # (path, size, mtime) in <out>/_parse_cache.json: only cache files that changed since the last build are parsed.
    memo_path = out_dir / "_parse_cache.json"
    try:
        memo = json.loads(memo_path.read_text()) if memo_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        memo = {}
    new_memo: dict[str, Any] = {}
    results: dict[tuple, list[float]] = defaultdict(lambda: [0, 0.0])
    for f in sorted((cache_root / "transfer").glob("*/*.json")):
        if ".shard-" in f.name:
            continue
        st = f.stat()
        stamp = [st.st_size, st.st_mtime_ns]
        hit = memo.get(str(f))
        if hit and hit["stamp"] == stamp:
            agg = hit["agg"]
        else:
            try:
                rows = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            acc: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
            for r in rows.values():
                comp, val = r.get("components", {}), r.get("value", {})
                if not isinstance(val, dict) or val.get("correct") is None:
                    continue
                k = "\t".join((comp.get("benchmark", f.stem), comp.get("mapper_digest", ""), comp.get("arm", "")))
                acc[k][0] += 1
                acc[k][1] += float(val["correct"])
            agg = dict(acc)
        new_memo[str(f)] = {"stamp": stamp, "agg": agg}
        for k, (n, tot) in agg.items():
            bench, digest, arm = k.split("\t")
            cell = results[(f.parent.name, bench, digest, arm)]
            cell[0] += n
            cell[1] += tot
    by_digest = {m["digest"]: m for m in mappers if m["digest"]}
    res_rows = []
    for (pair, bench, digest, arm), (n, tot) in sorted(results.items()):
        m = by_digest.get(digest)
        res_rows.append({"pair": pair.replace("-to-", "->"), "benchmark": bench, "arm": arm, "mapper_digest": digest,
                         "n": n, "accuracy": tot / n,
                         "status": "current" if digest in current_digests else
                                   (m["status"] if m else "superseded"),
                         "slug": m["slug"] if m else ""})
    out_dir.mkdir(parents=True, exist_ok=True)
    from .artifacts import write_json_atomic

    write_json_atomic(memo_path, new_memo)
    (out_dir / "mappers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mappers))
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res_rows))
    _write_md(out_dir / "INDEX.md", mappers, res_rows)
    counts = defaultdict(int)
    for m in mappers:
        counts[m["status"]] += 1
    counts["result_sets"] = len(res_rows)
    counts["result_sets_superseded"] = sum(r["status"] == "superseded" for r in res_rows)
    return dict(counts)


def _write_md(path: Path, mappers: list[dict], results: list[dict]) -> None:
    from datetime import datetime, timezone

    n_res = defaultdict(lambda: defaultdict(int))
    for r in results:
        n_res[r["mapper_digest"]][r["benchmark"]] += r["n"]
    lines = [f"# Mapper + result index", "", f"_Generated by `python -m kvt.index build` "
             f"({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC). Do not edit by hand._", "",
             "Status: `current` | `legacy-v1-doc-order` (learned stage drawn with the pre-10-07 doc order, decided from "
             "the fit time; a re-fit would differ under the same key -- do not compare against current fits) | "
             "`doc-order-uncertain` | `ambiguous-config` | `unknown-config` | `archived`. Config source: sidecar (saved at fit time) > queue history (exact replayed command) > "
             "registered preset (closed-form only).", ""]
    for pair in sorted({m["pair"] for m in mappers}):
        lines += [f"## {pair}", "", "| status | config (explicit) | method | key | k | digest | eval rows | ids |",
                  "|---|---|---|---|---|---|---|---|"]
        for m in sorted((m for m in mappers if m["pair"] == pair), key=lambda m: (m["status"], m["slug"])):
            ev = ", ".join(f"{b}:{n}" for b, n in sorted(n_res[m["digest"]].items())) if m["digest"] else ""
            ids = ", ".join(m["legacy_ids"][:3]) + (" …" if len(m["legacy_ids"]) > 3 else "")
            lines.append(f"| {m['status']} | {m['slug'] or '?'} | {m['method']} | `{m['calib_key']}` | "
                         f"{m['selected_k']} | `{(m['digest'] or '')[:10]}` | {ev} | {ids} |")
        lines.append("")
    sup = [r for r in results if r["status"] == "superseded"]
    lines += ["## Superseded result sets (mapper digest no longer selected anywhere)", "",
              f"{len(sup)} result sets; kept in the caches but never used by the analysis tools (they filter by the "
              "currently selected digest).", ""]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    import os

    ap = argparse.ArgumentParser(prog="python -m kvt.index")
    ap.add_argument("cmd", choices=["build", "backfill", "repair-records", "archive"])
    ap.add_argument("--apply", action="store_true", help="backfill: actually write (default: dry run)")
    ap.add_argument("--history", nargs="*", default=None,
                    help="queue job files (default: $KVT_CACHE_ROOT/../q1006*/jobs*)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from .cache import CACHE_ROOT
    from .store import MAPPER_ROOT

    history = args.history if args.history is not None else sorted(
        glob.glob(str(CACHE_ROOT.parent / "q1006*" / "jobs*")))
    done_files = sorted(glob.glob(str(CACHE_ROOT.parent / "q1006*" / "done*")))
    out = Path(args.out) if args.out else MAPPER_ROOT.parent / "index"
    if args.cmd == "build":
        print(json.dumps(build(MAPPER_ROOT, CACHE_ROOT, history, out, done_files), indent=1))
        print(f"wrote {out}/INDEX.md")
    elif args.cmd == "backfill":
        print(json.dumps(backfill(out, dry_run=not args.apply), indent=1))
    elif args.cmd == "repair-records":
        print(json.dumps(repair_records(out, dry_run=not args.apply), indent=1))
    elif args.cmd == "archive":
        print(json.dumps(archive(out, MAPPER_ROOT, CACHE_ROOT, dry_run=not args.apply), indent=1))
    return 0


ARCHIVE_RULES = (  # (reason, predicate on an index row) -- first match wins; everything else stays live
    ("unknown-config", lambda m: m["status"] == "unknown-config"),
    ("pooled-evalmatched-longqa", lambda m: "evalmatched-longqa" in json.dumps(m.get("legacy_ids", []))),
    ("smoke-test", lambda m: any(x in json.dumps(m.get("legacy_ids", [])) + (m.get("slug") or "")
                                 for x in ("smoke", " n6+2 "))),
    ("methods-archive", lambda m: any(re.search(r"(_k0_|_ao\d|_am\d|_hs\d|^rwridge)", i)
                                      for i in m.get("legacy_ids", [])) or m["method"] == "rwridge"),
)


def archive(index_dir: Path, mapper_root: Path, cache_root: Path, *, dry_run: bool = True) -> dict[str, Any]:
    """MOVE (never delete) stale mappers to ``<pair>/_archive/<reason>/`` (all k candidates + selection + config
    record) and superseded eval rows to ``$KVT_CACHE_ROOT/_archive/transfer/<pair>/<bench>.json`` (same row
    format). Live analysis only ever reads selected mappers' digests, so nothing current changes. Old-doc-order
    (v1) mappers are NOT archived: existing reports are built on them; they stay labelled in the index."""
    import shutil

    from .artifacts import shared_write_lock, write_json_atomic

    moved: dict[str, Any] = {"mappers": defaultdict(int), "files": 0, "rows": 0}
    for line in (index_dir / "mappers.jsonl").read_text().splitlines():
        m = json.loads(line)
        if m["status"] == "archived":
            continue
        reason = next((r for r, pred in ARCHIVE_RULES if pred(m)), None)
        if reason is None:
            continue
        sel = Path(m["selection_file"])
        dest = sel.parent / "_archive" / reason
        stem = sel.name[len("selection-"):-len(".json")]  # l<lam>-s<S>-std<0|1>-<key>[-method]
        lam_s_std, rest = stem.split("-", 3)[:3], stem.split("-", 3)[3]
        pattern = f"mapper-k*-{'-'.join(lam_s_std)}-{rest}.safetensors"
        files = [sel, sel.with_name(sel.stem + ".config.json"), sel.with_name(sel.stem + ".progress.json"),
                 *sel.parent.glob(pattern)]
        files = [f for f in files if f.exists()]
        moved["mappers"][reason] += 1
        moved["files"] += len(files)
        if not dry_run:
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.move(str(f), str(dest / f.name))
    # superseded eval rows: digests of NO mapper file still live in the store (any k candidate counts as live, so
    # `--k` diagnostic arms stay; overwritten / archived mappers' rows move). Computed AFTER the mapper moves.
    live: set[str] = set()
    for man in mapper_root.glob("*/manifest.json"):
        try:
            rows_m = json.loads(man.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        latest: dict[str, dict] = {}  # store.record dedupes by ABSOLUTE path, so a refit on another machine leaves the
        for r in rows_m:              # old row behind: the last row per file name is the file's current content
            latest[Path(r.get("path", "")).name] = r
        for name, r in latest.items():
            if (man.parent / name).exists():
                live.add(r.get("digest", ""))
    if dry_run:  # the mappers that WOULD move are not live either
        doomed = {json.loads(l)["digest"] for l in (index_dir / "mappers.jsonl").read_text().splitlines()
                  if next((r for r, pred in ARCHIVE_RULES if pred(json.loads(l))), None)}
        live -= doomed
    for f in sorted((cache_root / "transfer").glob("*/*.json")):
        if ".shard-" in f.name:
            continue
        rows = json.loads(f.read_text())
        old = {k: r for k, r in rows.items() if r.get("components", {}).get("mapper_digest") not in live
               and r.get("components", {}).get("mapper_digest")}
        if not old:
            continue
        moved["rows"] += len(old)
        if dry_run:
            continue
        arch = cache_root / "_archive" / "transfer" / f.parent.name / f.name
        with shared_write_lock(f):
            cur = json.loads(f.read_text())
            gone = {k: cur[k] for k in old if k in cur}
            prev = json.loads(arch.read_text()) if arch.exists() else {}
            arch.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(arch, {**prev, **gone})  # archive first, then drop from the live file
            write_json_atomic(f, {k: r for k, r in cur.items() if k not in gone})
    moved["mappers"] = dict(moved["mappers"])
    moved["dry_run"] = dry_run
    return moved


def _rebuilt_record(cfg: dict, m: dict) -> dict:
    """A config record whose run_hash / calib_key are RECOMPUTED from the typed config (incl. the old-doc-order flag,
    which changes run_hash), so `RunConfig.from_dict` rebuilds it and the collision guard compares the right hash."""
    import dataclasses as _dc

    from .runconfig import RunConfig

    core = {k: v for k, v in cfg.items() if k not in ("run_hash", "calib_key", "slug")}
    rc = _dc.replace(RunConfig.from_dict(core), legacy_v1_doc_order=cfg.get("doc_order") == "v1")
    provenance = {k: cfg[k] for k in ("calibration_preset", "flags", "legacy_ids", "fit_job_ids", "fit_device",
                                      "all_run_hashes", "doc_order") if k in cfg}
    return {**rc.to_dict(), **provenance, "pair": m["pair"], "selected_k": m["selected_k"], "digest": m["digest"],
            "source": "backfill: queue history (exact queued command, resolved by kvt.runconfig)",
            "status_at_backfill": m["status"]}


def repair_records(index_dir: Path, *, dry_run: bool = True) -> dict[str, int]:
    """Rebuild every BACKFILLED record from its own typed fields; records that do not round-trip (e.g. the first
    backfill wrote old-doc-order runs with the current-order run_hash) are moved to <pair>/_archive/records/ and
    rewritten. Records written by `kvt learn` at fit time are never touched."""
    import shutil
    import time

    from .artifacts import write_json_atomic
    from .runconfig import RunConfig

    counts = {"ok": 0, "repaired": 0, "not_backfill": 0}
    for line in (index_dir / "mappers.jsonl").read_text().splitlines():
        m = json.loads(line)
        sel = Path(m["selection_file"])
        side = sel.with_name(sel.stem + ".config.json")
        if not side.exists():
            continue
        rec = json.loads(side.read_text())
        if not str(rec.get("source", "")).startswith("backfill"):
            counts["not_backfill"] += 1
            continue
        try:
            RunConfig.from_dict(rec)
            counts["ok"] += 1
            continue
        except ValueError:
            pass
        fixed = _rebuilt_record(rec, m)
        RunConfig.from_dict(fixed)  # must round-trip now
        counts["repaired"] += 1
        if not dry_run:
            arch = sel.parent / "_archive" / "records"
            arch.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(side, arch / f"{side.name}.{int(time.time())}")  # geesefs: no utime -> no copy2
            write_json_atomic(side, fixed)
    return counts


def backfill(index_dir: Path, *, dry_run: bool = True) -> dict[str, int]:
    """Write <selection>.config.json for every indexed mapper that has none, from its queue-history config
    (never from preset inference, never for ambiguous/unknown). Existing records are never touched."""
    from .artifacts import write_json_atomic

    counts = {"written": 0, "exists": 0, "skipped": 0}
    for line in (index_dir / "mappers.jsonl").read_text().splitlines():
        m = json.loads(line)
        sel = Path(m["selection_file"])
        side = sel.with_name(sel.stem + ".config.json")
        if side.exists():
            counts["exists"] += 1
            continue
        if m["config_source"] != "queue history" or m["status"] not in (
                "current", "legacy-v1-doc-order", "doc-order-uncertain"):
            counts["skipped"] += 1
            continue
        rec = _rebuilt_record(m["config"], m)
        if not dry_run:
            write_json_atomic(side, rec)
        counts["written"] += 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
