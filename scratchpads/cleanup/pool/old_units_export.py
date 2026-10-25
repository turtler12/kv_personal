"""One-off (pod, separate process, OLD code on PYTHONPATH=/root/kvt_ref): run the old generic_data pool path
(fetch -> scan -> build_pool) exactly as it built generic-mix-v1, check the rebuild equals v1 (sha256), and export
the pool-side kept candidate units in their fixed order as the tokenizer-free input of kvt.data.pool.

Never touches the self-study side (no build_selfstudy* call). Writes only under $KVT_GEN_RAW and the out dir.
    python old_units_export.py <out_dir>
"""

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from kvt import generic_data as G

V1_SHA = "b446e0d3efd5438a6d415cd5bc0d876ead7927091d2b816269bcab1c620bb4ec"


def main(out: Path) -> None:
    t0 = time.time()
    G.fetch()
    print(f"[export] fetch done {time.time() - t0:.0f}s", flush=True)
    units, rec = G.scan(procs=48)
    print(f"[export] scan done {time.time() - t0:.0f}s", flush=True)
    done = G.build_pool()
    print(f"[export] old build_pool sha {done['sha256']} (v1 {V1_SHA}) equal={done['sha256'] == V1_SHA}", flush=True)
    side = G.kept(units, rec, "pool")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, us in side.items():
        for u in us:
            row = {"key": key, "family": u.family, "source": u.source, "uid": u.uid, "group": u.group, "text": u.text}
            if "license" in u.meta:
                row["license"] = u.meta["license"]
            rows.append(row)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    (out / "units.jsonl").write_bytes(payload)
    drops = {uid: {"drop": r["drop"], **({"info": r["drop_info"]} if "drop_info" in r else {})}
             for uid, r in rec.items() if r["drop"] is not None}
    meta = {"units_sha256": hashlib.sha256(payload).hexdigest(), "units": len(rows),
            "per_key": dict(Counter(r["key"] for r in rows)),
            "order": {k: [u.uid for u in us][:3] for k, us in side.items()},
            "decontam": G.decontam_summary(units, rec), "dropped": drops,
            "web_excluded_rows": G.web_excluded(), "old_build_sha256": done["sha256"],
            "old_build_equals_v1": done["sha256"] == V1_SHA, "params": done["params"]}
    (out / "export.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"[export] wrote {len(rows)} units ({len(payload) / 1e6:.1f} MB) {meta['per_key']} "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
