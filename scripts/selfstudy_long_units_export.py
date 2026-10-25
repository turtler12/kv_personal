"""One-off (pod, separate process, the LEGACY tree on PYTHONPATH, e.g. /root/kvt_ref): the EXTENDED candidate units
of the long self-study sets (``python -m kvt.data.selfstudy_build build --select long``), made by the old
``kvt.generic_data`` code with two widened inputs and nothing else changed:

  code  codeparrot/github-code-clean @ the same pinned revision, parquet shards 0 .. N_SHARDS - 1 (of 880; v1: 0-3),
        same Python + permissive-license + DevEval-repo filters, grouped by repo as v1;
  web   every doc of the FineWeb-long pool rows250k-2250k (v1: the first 3,000 candidates in hash order), the 232
        stage-1 base docs excluded as v1;
  dialogue  unchanged (every MeetingBank meeting was already a candidate).

Every candidate unit (old + new) goes through the old scan: ZebraLogic strict 13-gram, DevEval / QMSum / long-QA
refined rule (pool-df over ALL candidate units of this widened set). Exported: the kept code / web / dialogue units of
the SELF-STUDY and STREAM sides (never the pool side), with ``side`` (+ ``shard`` for code), in the old unit order;
checked disjoint from every stage-1 pool pin's parts. Puzzle / chat are not exported (the long sets take them from
generic-selfstudy-units-v1 unchanged). Pinned by ``python -m kvt.data.selfstudy_build pin-units --long <out_dir>``.

    python selfstudy_long_units_export.py <out_dir> <n_shards> <v1 scan record scan-v1-*.json> <pool pin jsonl>...
"""

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from kvt import generic_data as G

FAMS = ("code", "web", "dialogue")
SIDES = ("selfstudy", "stream")


def main(out: Path, n_shards: int, v1_scan: Path, pool_pins: list[Path]) -> None:
    import pyarrow.parquet as pq

    t0 = time.time()
    p = G.PINS["code"]
    G.PINS["code"] = G.Pin(p.repo, p.rev, tuple(f"data/train-{i:05d}-of-00880.parquet" for i in range(n_shards)),
                           p.license)
    G.CANDIDATES["web"] = None
    G.fetch()
    print(f"[long-export] fetch done {time.time() - t0:.0f}s", flush=True)
    units, rec = G.scan(procs=48)
    print(f"[long-export] scan done {time.time() - t0:.0f}s", flush=True)
    shard_of: dict[str, int] = {}
    for i, f in enumerate(G.PINS["code"].files):
        t = pq.read_table(G.pin_dir("code") / f, columns=["repo_name", "path", "language"])
        for repo, path, lang in zip(*(t.column(c).to_pylist() for c in ("repo_name", "path", "language"))):
            if lang == "Python":
                shard_of.setdefault(f"code:{repo}/{path}", i)
    v1_rec = json.loads(v1_scan.read_text())          # the v1 scan record: every v1 candidate's decision
    drops = {uid: r["drop"] for uid, r in rec.items() if r["drop"] is not None}
    flipped = {uid: [r["drop"], rec[uid]["drop"]] for uid, r in v1_rec.items() if r["drop"] != rec[uid]["drop"]}
    pool_parts: set[str] = set()
    for pp in pool_pins:
        for line in pp.read_bytes().split(b"\n"):
            if line.strip():
                pool_parts.update(json.loads(line)["parts"])
    rows, clash = [], []
    for key in FAMS:
        for u in units[key]:
            if rec[u.uid]["drop"] is not None:
                continue
            side = G.side_of(u.group)
            if side not in SIDES:
                continue
            if u.uid in pool_parts:
                clash.append(u.uid)
            r = {"key": key, "family": u.family, "source": u.source, "uid": u.uid, "group": u.group, "side": side}
            if key == "code":
                r.update(path=u.meta["path"], license=u.meta["license"], shard=shard_of[u.uid], text=u.text)
            elif key == "web":
                r["text"] = u.text
            else:
                r["segments"] = u.meta["segments"]
            rows.append(r)
    if clash:
        raise AssertionError(f"{len(clash)} exported units are parts of a stage-1 pool pin: {clash[:3]}")
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "units.jsonl").write_bytes(payload)
    summ = G.decontam_summary(units, rec)
    meta = {"units_sha256": hashlib.sha256(payload).hexdigest(), "units": len(rows),
            "per_key_side": {k: dict(Counter(r["side"] for r in rows if r["key"] == k)) for k in FAMS},
            "code_shards": len(G.PINS["code"].files),
            "decontam": {k: summ[k] for k in FAMS} | {"stream_side_kept": {
                k: sum(rec[u.uid]["drop"] is None and G.side_of(u.group) == "stream" for u in units[k])
                for k in FAMS}},
            "dropped": {uid: d for uid, d in drops.items() if uid.split(":")[0] in ("code", "fineweb", "meetingbank")},
            "drops_changed_vs_v1_scan": flipped, "v1_scan": str(v1_scan), "pool_pins_checked": [str(x) for x in pool_pins],
            "pool_parts_checked": len(pool_parts), "web_excluded_rows": G.web_excluded(),
            "params": {"builder": f"kvt.generic_data {G.VERSION} (widened: code shards, web candidates)",
                       "pins": {"code": [G.PINS["code"].repo, G.PINS["code"].rev, f"data/train-00000 .. "
                                         f"{n_shards - 1:05d}-of-00880.parquet", G.PINS["code"].license],
                                "dialogue": [G.PINS["dialogue"].repo, G.PINS["dialogue"].rev,
                                             list(G.PINS["dialogue"].files), G.PINS["dialogue"].license]},
                       "web": [G.WEB_POOL, G.WEB_SHA, G.BASE_EXCLUDE], "candidates": G.CANDIDATES,
                       "permissive": list(G.PERMISSIVE), "strict": list(G.STRICT), "refined": list(G.REFINED),
                       "sides": list(SIDES)}}
    (out / "export.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"[long-export] wrote {len(rows)} units ({len(payload) / 1e6:.1f} MB) {meta['per_key_side']} "
          f"decontam decisions changed vs the v1 scan: {len(flipped)}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), [Path(x) for x in sys.argv[4:]])
