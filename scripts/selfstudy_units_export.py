"""One-off (pod, separate process, the LEGACY tree on PYTHONPATH, e.g. /root/kvt_ref): run the old ``kvt.generic_data``
self-study path exactly as it built generic-selfstudy-v1 (fetch -> scan -> build_selfstudy), check the rebuild equals
the legacy v1 file (sha256 41ee9cde...) and the decontamination equals the recorded one of the pool units pin, then
export the SELF-STUDY side kept candidate units in their fixed order: the tokenizer-free input of
``kvt.data.selfstudy_build`` (pinned as ``data/generic-selfstudy-units-v1/`` by ``python -m kvt.data.selfstudy_build
pin-units <out_dir>``). The pool-side twin is ~/kv_cache scratchpads/cleanup/pool/old_units_export.py.

Each exported row carries only what the self-study rule reads (no solutions, no AM responses):
  code      {key, family, source, uid, group = repo, path, license, text = "# file: <repo>/<path>\\n" + code}
  dialogue  {key, family, source, uid, group, segments = [{text, reference}, ...]}  (one meeting, csv order)
  web       {key, family, source, uid, group, text}                                   (the stripped FineWeb doc)
  puzzle    {key = openthoughts | kk | fld, family, source, uid, group, problem}
  chat      {key, family, source, uid, group, prefix}       (the AM prompt prefix, legacy Qwen3 rendering, verbatim)

    python selfstudy_units_export.py <out_dir> [<pool units MANIFEST.json>]
"""

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from kvt import generic_data as G

V1_SHA = "41ee9cde6b78c5468a61a9105e921114232ca6cd743aa39f24a82299dca69cb4"


def row_of(key: str, u: "G.Unit") -> dict:
    r = {"key": key, "family": u.family, "source": u.source, "uid": u.uid, "group": u.group}
    if u.family == "code":
        r.update(path=u.meta["path"], license=u.meta["license"], text=u.text)
    elif u.family == "dialogue":
        r["segments"] = u.meta["segments"]
    elif u.family == "web":
        r["text"] = u.text
    elif u.family == "puzzle":
        r["problem"] = u.meta["problem"]
    elif u.family == "chat":
        r["prefix"] = u.meta["prefix"]
    else:
        raise AssertionError(u.family)
    return r


def main(out: Path, pool_manifest: Path | None) -> None:
    t0 = time.time()
    G.fetch()
    print(f"[export] fetch done {time.time() - t0:.0f}s", flush=True)
    units, rec = G.scan(procs=48)
    print(f"[export] scan done {time.time() - t0:.0f}s", flush=True)
    drops = {uid: r["drop"] for uid, r in rec.items() if r["drop"] is not None}
    drops_equal = None
    if pool_manifest is not None:
        recorded = {uid: d["drop"] for uid, d in json.loads(pool_manifest.read_text())["provenance"]["dropped"].items()}
        drops_equal = recorded == drops
        print(f"[export] decontam drops {len(drops)} == pool-units pin record {len(recorded)}: {drops_equal}",
              flush=True)
    meta_old = G.build_selfstudy(procs=48)
    print(f"[export] old build_selfstudy sha {meta_old['sha256']} (v1 {V1_SHA}) equal={meta_old['sha256'] == V1_SHA}",
          flush=True)
    side = G.kept(units, rec, "selfstudy")
    rows = [row_of(key, u) for key, us in side.items() for u in us]
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "units.jsonl").write_bytes(payload)
    meta = {"units_sha256": hashlib.sha256(payload).hexdigest(), "units": len(rows),
            "per_key": dict(Counter(r["key"] for r in rows)),
            "order": {k: [u.uid for u in us][:3] for k, us in side.items()},
            "decontam": G.decontam_summary(units, rec), "dropped": drops, "drops_equal_pool_units_pin": drops_equal,
            "web_excluded_rows": G.web_excluded(), "old_build_sha256": meta_old["sha256"],
            "old_build_equals_v1": meta_old["sha256"] == V1_SHA,
            "params": {"builder": f"kvt.generic_data {G.VERSION}",
                       "pins": {k: [p.repo, p.rev, list(p.files), p.license] for k, p in G.PINS.items()},
                       "web": [G.WEB_POOL, G.WEB_SHA, G.BASE_EXCLUDE], "chat": ["am-qwen3 reasoning", G.CHAT_SEED,
                                                                              G.CHAT_ROWS],
                       "candidates": G.CANDIDATES, "permissive": list(G.PERMISSIVE), "strict": list(G.STRICT),
                       "refined": list(G.REFINED), "grid": G.GRID.pattern, "ot_domains": list(G.OT_DOMAINS)}}
    (out / "export.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"[export] wrote {len(rows)} units ({len(payload) / 1e6:.1f} MB) {meta['per_key']} {time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
