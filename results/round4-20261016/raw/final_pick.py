import json, sys
sys.path.insert(0, "/home/ubuntu/kv_r4data/research")
sys.path.insert(0, "/home/ubuntu/kv_r4data")
import numpy as np
from kvt.reasoning_corpus import eval_gram_hashes, gram_hashes
grams = eval_gram_hashes()
def nhits(t): return int(np.intersect1d(gram_hashes(t), grams, assume_unique=True).size)

cands = {}
for f in ("/home/ubuntu/r4logs/resp_regen.jsonl", "/home/ubuntu/r4logs/resp_regen_b.jsonl"):
    for l in open(f):
        r = json.loads(l); cands.setdefault(r["id"], []).append(r)
picked = {}
for rid, cs in cands.items():
    clean = [c for c in sorted(cs, key=lambda x: x["attempt"]) if c["response"].strip() and nhits(c["response"]) == 0]
    if clean:
        picked[rid] = clean[0] | {"note": "regen-clean"}
    else:
        best = min(cs, key=lambda c: (nhits(c["response"]), c["attempt"]))
        picked[rid] = best | {"note": "regen-best-dirty(hits=%d)" % nhits(best["response"])}
    print(rid, "->", picked[rid]["note"], "attempt", picked[rid]["attempt"])
n = 0
with open("/home/ubuntu/r4logs/resp_final.jsonl", "w") as f:
    for l in open("/home/ubuntu/r4logs/resp_all.jsonl"):
        r = json.loads(l)
        if r["id"] in picked:
            c = picked[r["id"]]
            r = {"id": r["id"], "response": c["response"], "finish_reason": c["finish_reason"],
                 "regen_attempt": c["attempt"], "note": c["note"]}
            n += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("substituted", n)
