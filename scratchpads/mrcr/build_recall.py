"""Build the generic RECALL prompt-set pin (branch mrcr-investigate, 2026-10-24): generic-selfstudy-v4-qwen3 + a
"recall" row per v4 multichat row, for the generic recipe (no eval data).

Why: the K/V splice probe (NOTES.md section 2) puts the generic map's MRCR deficit in the MAPPED EARLIER ASSISTANT
REPLIES (native reply rows: exact 3 -> 26 of 100), i.e. reproducing an earlier reply of a mapped chat history
verbatim. v4 asks that of only ~25 of its 1,656 rows ("repeat" refer rows).

Rows: v4's 1,656 rows verbatim + 276 recall rows: each of v4's 276 multichat rows' history (real WildChat turns, the
mapped prefix) unchanged, with a new final user turn "Repeat your answer to my {nth} message word for word." (the
multichat builder's own "repeat" template, kvt/data/multichat.py REFER_TEMPLATES), nth = j, j uniform over the history's
user turns 1..k (seeded by the row id: sha256("recall-v1" NUL id)). id = "<v4 id>#recall"; fill {ask, kind "recall",
refer "repeat", turn j, cut k}. The ask is shorter than any v4 ask budget needs (history unchanged, v4's rule
prompt <= 31,744 tokens). Order: held-out = v4's first 120 + the recall rows of v4's held-out multichat rows (20),
interleaved; train = v4's train rows + the other 256 recall rows, interleaved evenly.

  python scratchpads/mrcr/build_recall.py --out-pin generic-selfstudy-v4rc-qwen3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

from kvt import paths
from kvt.data.multichat import REFER_TEMPLATES, ordinal
from kvt.data.sources import read_pin

SALT = "recall-v1"


def interleave(a: list, b: list) -> list:
    out, j = [], 0
    for i, x in enumerate(a):
        out.append(x)
        while j < len(b) and (j + 1) * len(a) <= (i + 1) * len(b):
            out.append(b[j])
            j += 1
    out.extend(b[j:])
    return out


def recall_row(r: dict) -> dict:
    msgs = r["messages"]
    k = len(msgs) // 2
    assert len(msgs) == 2 * k and all(m["role"] == ("user", "assistant")[i % 2] for i, m in enumerate(msgs)), r["id"]
    j = 1 + int(hashlib.sha256(f"{SALT}\0{r['id']}".encode()).hexdigest(), 16) % k
    ask = dict(REFER_TEMPLATES)["repeat"].format(nth=ordinal(j))
    return {"id": f"{r['id']}#recall", "family": "multichat", "context": "",
            "fill": {"ask": ask, "kind": "recall", "refer": "repeat", "turn": str(j), "cut": str(k)},
            "messages": msgs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-pin", default="generic-selfstudy-v4rc-qwen3")
    a = ap.parse_args()
    t0 = time.time()
    _man, gsha, gen = read_pin("generic-selfstudy-v4-qwen3", "contexts.jsonl")
    assert len(gen) == 1656
    held_rc = [recall_row(r) for r in gen[:120] if r["family"] == "multichat"]
    train_rc = [recall_row(r) for r in gen[120:] if r["family"] == "multichat"]
    rows = interleave(gen[:120], held_rc) + interleave(gen[120:], train_rc)
    assert len({r["id"] for r in rows}) == len(rows)
    out = paths.hot(paths.data_rel(a.out_pin))
    out.mkdir(parents=True, exist_ok=False)
    body = b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows)
    (out / "contexts.jsonl").write_bytes(body)
    counts = {"rows": len(rows), "heldout": 120 + len(held_rc), "train": len(rows) - 120 - len(held_rc),
              "recall_heldout": len(held_rc), "recall_train": len(train_rc)}
    prov = {
        "context_cap": 31744, "max_prompt": 31744, "context_len": 32768, "answers_cap": 1024,
        "count_tokenizer": {"cut": "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218",
                            "fingerprint": "2eb4363eec701dc7"},
        "derived_from": {"builder": "scratchpads/mrcr/build_recall.py (branch mrcr-investigate)",
                         "base_pin": "generic-selfstudy-v4-qwen3", "base_sha256": gsha},
        "rules": {"recall": "one row per v4 multichat row: same history, final user turn 'Repeat your answer to my "
                            "{nth} message word for word.', nth = 1 + int(sha256('recall-v1' NUL id), 16) % k (k = user "
                            "turns of the history); id '<id>#recall'",
                  "order": "held-out = v4's first 120 + their multichat rows' recall rows, interleaved; train = v4's "
                           "rows 120.. + the other recall rows, interleaved evenly",
                  "counts": json.dumps(counts, sort_keys=True)},
    }
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "files": [{"path": "contexts.jsonl", "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)}],
           "pin": a.out_pin, "provenance": prov}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(json.dumps(counts), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
