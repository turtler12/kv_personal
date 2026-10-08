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
order; a re-fit would differ under the same key); ``unknown-config``; ``archived`` (under ``<pair>/_archive``).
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
                                       "legacy_ids": [], "fit_device": None})
            row["legacy_ids"] = sorted(set(row["legacy_ids"]) | {jid.split("__")[0]})
            if "--fit-device" in toks:
                row["fit_device"] = toks[toks.index("--fit-device") + 1]
    return out


def _preset_configs() -> dict[tuple[str, str], dict]:
    """(method, calib_key) -> config for closed-form runs of every REGISTERED preset."""
    from .calibration import CALIBRATIONS
    from .runconfig import from_learn_args

    out = {}
    for name in list(CALIBRATIONS):
        # closed-form runs, plus ridge_distill with ALL-default flags (the bare legacy "kv_r16_d200" slot)
        for method, flags in (("ridge", []), ("rwridge", []), ("heterofold", ["--no-calibrate"]),
                              ("ridge_distill", [])):
            try:
                rc = from_learn_args(method, name, flags)
            except Exception:
                continue
            out.setdefault((method, rc.calib_key()), {**rc.to_dict(), "calibration_preset": name,
                                                       "inferred_from": "registered preset + default flags"})
    return out


def build(mapper_root: Path, cache_root: Path, history: list[str], out_dir: Path) -> dict[str, int]:
    hist = _history_configs(history)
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
            elif (method, key) in presets:
                cfg, source = presets[(method, key)], "registered preset + default flags (inferred)"
            archived = "_archive" in sel.parts
            status = ("archived" if archived else "unknown-config" if cfg is None else
                      "legacy-v1-doc-order" if cfg.get("legacy_v1_doc_order") else "current")
            if status == "current":
                current_digests.add(digest)
            mappers.append({"pair": pair, "method": method, "lambda": lam, "stride": stride, "standardize": std,
                            "calib_key": key, "selected_k": js.get("selected_k"), "digest": digest,
                            "selection_file": str(sel), "status": status, "config_source": source,
                            "slug": (cfg or {}).get("slug", ""), "legacy_ids": (cfg or {}).get("legacy_ids", []),
                            "config": cfg})
    # ---- eval results: (pair, benchmark, digest, arm) -> rows / accuracy
    results: dict[tuple, list[float]] = defaultdict(list)
    for f in sorted((cache_root / "transfer").glob("*/*.json")):
        if ".shard-" in f.name:
            continue
        try:
            rows = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for r in rows.values():
            comp, val = r.get("components", {}), r.get("value", {})
            if not isinstance(val, dict) or val.get("correct") is None:
                continue
            results[(f.parent.name, comp.get("benchmark", f.stem), comp.get("mapper_digest", ""),
                      comp.get("arm", ""))].append(float(val["correct"]))
    by_digest = {m["digest"]: m for m in mappers if m["digest"]}
    res_rows = []
    for (pair, bench, digest, arm), v in sorted(results.items()):
        m = by_digest.get(digest)
        res_rows.append({"pair": pair.replace("-to-", "->"), "benchmark": bench, "arm": arm, "mapper_digest": digest,
                         "n": len(v), "accuracy": sum(v) / len(v),
                         "status": "current" if digest in current_digests else
                                   (m["status"] if m else "superseded"),
                         "slug": m["slug"] if m else ""})
    out_dir.mkdir(parents=True, exist_ok=True)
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
             "Status: `current` | `legacy-v1-doc-order` (learned stage drawn with the pre-10-07 doc order; a re-fit "
             "would differ under the same key -- do not compare against current fits) | `unknown-config` | "
             "`archived`. Config source: sidecar (saved at fit time) > queue history (exact replayed command) > "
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
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--history", nargs="*", default=None,
                    help="queue job files (default: $KVT_CACHE_ROOT/../q1006*/jobs*)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from .cache import CACHE_ROOT
    from .store import MAPPER_ROOT

    history = args.history if args.history is not None else sorted(
        glob.glob(str(CACHE_ROOT.parent / "q1006*" / "jobs*")))
    out = Path(args.out) if args.out else MAPPER_ROOT.parent / "index"
    print(json.dumps(build(MAPPER_ROOT, CACHE_ROOT, history, out), indent=1))
    print(f"wrote {out}/INDEX.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
