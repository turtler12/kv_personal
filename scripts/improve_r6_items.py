import json, sys
R = sys.argv[1]
ids = open("/root/kvt/improve/screen20_docmath_ids.txt").read().split()
def load(p):
    rows = {}
    for l in open(p).read().splitlines()[1:]:
        r = json.loads(l); rows[r["id"]] = r
    for l in open(p.replace(".jsonl", ".scores") + "/docmath@v1.jsonl").read().splitlines()[1:]:
        s = json.loads(l)
        if s["id"] in rows:
            rows[s["id"]].update(ok=s["correct"], pred2=s["detail"].get("pred"), b=s["detail"].get("bucket"))
    return rows
D = "/root/kvt/improve/ref_gemma/"
A = {"natg": load(R + "/dcfba7d3da504962.jsonl"), "map": load(D + "1990f8c611b643f6.jsonl"),
     "rec": load(D + "26b07726d542926f.jsonl"), "src": load(D + "c7982aa23ede1924.jsonl")}
extra = sys.argv[2:] 
for e in extra:
    k, p = e.split("=")
    A[k] = load(p)
def cnt(f): return sum(1 for i in ids if f(i))
print("natg==rec per item", cnt(lambda i: A["natg"][i]["ok"] == A["rec"][i]["ok"]), "/60")
print("natg right & map wrong", cnt(lambda i: A["natg"][i]["ok"] and not A["map"][i]["ok"]),
      "; map right & natg wrong", cnt(lambda i: A["map"][i]["ok"] and not A["natg"][i]["ok"]))
print("natg right & src wrong", cnt(lambda i: A["natg"][i]["ok"] and not A["src"][i]["ok"]),
      "; src right & natg wrong", cnt(lambda i: A["src"][i]["ok"] and not A["natg"][i]["ok"]))
h = json.loads(open(R + "/dcfba7d3da504962.jsonl").readline())["header"]
print("natg header native_slots", h["arm"].get("native_slots"), "backend", h["arm"].get("backend"))
for k in [x for x in A if x not in ("rec", "src")]:
    n = 0
    for i in ids:
        r = A[k].get(i)
        if r is None: continue
        if not r["ok"] and n < 3:
            n += 1
            t = r["text"] or ""
            ans = t[t.rfind("</think>") + 8:] if "</think>" in t else t[-300:]
            print(f"--- {k} {i} [{r['b']}] gold={r['gold']} pred={r['pred2']} finish={r['finish']} gen={r['gen_tokens']} rec_ok={A['rec'][i]['ok']}")
            print("   ", ans.strip().replace("\n", " ")[:300])
