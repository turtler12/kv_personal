"""Build the generic + MRCR mix prompt-set pin (branch mrcr-investigate, 2026-10-24; critic round 1, H5): a TASK map's
stage-2 set that keeps the generic rows so the guards (DevEval / ZebraLogic / RULER) stay, plus the MRCR task rows.

Rows (contexts.jsonl, prompt order; held-out = the first 145, train = the rest):
  held-out: generic-selfstudy-v4-qwen3's 120 held-out rows (its first 120) and task-mrcr-v2-qwen3's 25 held-out rows
            (its first 25), one MRCR row after every 4-5 generic rows;
  train:    v4's 1,536 train rows (rows 120..1655) + the 240 MRCR train rows (rows 25..264) x 6 copies (copy c > 0 gets
            id "<id>#c<c>"; the receiver answers each copy separately), interleaved evenly. MRCR train share
            1,440 / 2,976 = 48%. Held-out MRCR conversations never appear in train (task pin split).
Every row verbatim from its pin (ids, contexts, fill, messages). Eval-matched data: a task map only.

  python scratchpads/mrcr/build_mix.py --out-pin generic-mrcr-mix-v1-qwen3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

from kvt import paths
from kvt.data.sources import read_pin

COPIES = 6   # --copies overrides


def interleave(a: list, b: list) -> list:
    """a and b merged evenly (b spread through a), order within each kept."""
    out, j = [], 0
    for i, x in enumerate(a):
        out.append(x)
        while j < len(b) and (j + 1) * len(a) <= (i + 1) * len(b):
            out.append(b[j])
            j += 1
    out.extend(b[j:])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-pin", default="generic-mrcr-mix-v1-qwen3")
    ap.add_argument("--copies", type=int, default=COPIES)
    a = ap.parse_args()
    t0 = time.time()
    gman, gsha, gen = read_pin("generic-selfstudy-v4-qwen3", "contexts.jsonl")
    mman, msha, mrcr = read_pin("task-mrcr-v2-qwen3", "contexts.jsonl")
    assert len(gen) == 1656 and len(mrcr) == 265
    held = interleave(gen[:120], mrcr[:25])
    copies = []
    for c in range(a.copies):
        for r in mrcr[25:]:
            copies.append(r if c == 0 else {**r, "id": f"{r['id']}#c{c}"})
    copies.sort(key=lambda r: (r["id"].split("#")[0], r["id"]))   # copies of one conversation adjacent
    train = interleave(gen[120:], copies)
    rows = held + train
    assert len({r["id"] for r in rows}) == len(rows)
    out = paths.hot(paths.data_rel(a.out_pin))
    out.mkdir(parents=True, exist_ok=False)
    body = b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows)
    (out / "contexts.jsonl").write_bytes(body)
    counts = {"rows": len(rows), "heldout": len(held), "train": len(train), "mrcr_train_rows": len(copies),
              "mrcr_heldout_rows": 25, "generic_train_rows": len(gen) - 120, "generic_heldout_rows": 120}
    prov = {
        "context_cap": 31744, "max_prompt": 31744, "context_len": 32768, "answers_cap": 1024,
        "count_tokenizer": {"cut": "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218",
                            "fingerprint": "2eb4363eec701dc7"},
        "derived_from": {"builder": "scratchpads/mrcr/build_mix.py (branch mrcr-investigate)",
                         "generic_pin": "generic-selfstudy-v4-qwen3", "generic_sha256": gsha,
                         "mrcr_pin": "task-mrcr-v2-qwen3", "mrcr_sha256": msha},
        "rules": {"rows": "held-out = v4's first 120 + task-mrcr's first 25 interleaved; train = v4 rows 120.. + "
                          f"task-mrcr rows 25.. x {a.copies} copies (copy c > 0 id '<id>#c<c>') interleaved evenly",
                  "counts": json.dumps(counts, sort_keys=True)},
    }
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "files": [{"path": "contexts.jsonl", "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}],
           "pin": a.out_pin, "provenance": prov}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(json.dumps(counts), json.dumps(prov), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
