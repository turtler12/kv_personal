"""Score a partial docmath@on RowLog (rows written so far) with kvt.scoring.docmath.docmath_correct; validated on a
complete file's own .scores. Writes OUT.jsonl (+ OUT.scores/docmath@v1.jsonl) for improve_r6_analyze.py.

    python r6_partial_score.py PARTIAL.jsonl OUT_STEM [CHECK.jsonl]
"""
import json, shutil, sys
from pathlib import Path
from kvt.scoring.docmath import docmath_correct

def rows(p):
    L = Path(p).read_text().splitlines()
    return L[0], [json.loads(l) for l in L[1:] if l.strip()]

def reply(r):
    t = r.get("text") or ""
    return t

def check(p):
    _, rs = rows(p)
    sc = {json.loads(l)["id"]: json.loads(l) for l in (Path(p).with_suffix(".scores") / "docmath@v1.jsonl").read_text().splitlines()[1:]}
    agree = sum(docmath_correct(reply(r), float(r["gold"]))[1] == sc[r["id"]]["correct"] for r in rs)
    print(f"check {p}: rescored {agree}/{len(rs)} agree with the stored scores")

src, out = sys.argv[1], Path(sys.argv[2])
if len(sys.argv) > 3:
    check(sys.argv[3])
head, rs = rows(src)
rs = [r for r in rs if r.get("pass", "first") == "first"]
out.with_suffix(".jsonl").write_text(head + "\n" + "".join(json.dumps(r) + "\n" for r in rs))
d = out.with_suffix(".scores"); d.mkdir(exist_ok=True)
ref = {}
for l in Path("/root/kvt/improve/ref_gemma/1990f8c611b643f6.scores/docmath@v1.jsonl").read_text().splitlines()[1:]:
    s = json.loads(l); ref[s["id"]] = s["detail"].get("bucket")
lines = ['{"header": {"scorer": "docmath@v1", "note": "partial rescore (r6_partial_score.py)"}}']
for r in rs:
    ans, ok = docmath_correct(reply(r), float(r["gold"]))
    lines.append(json.dumps({"id": r["id"], "correct": ok, "score": float(ok), "pass": "first",
                             "detail": {"pred": ans, "bucket": ref.get(r["id"])}}))
(d / "docmath@v1.jsonl").write_text("\n".join(lines) + "\n")
print(f"partial rows {len(rs)} scored -> {out}.jsonl; correct {sum(json.loads(l)['correct'] for l in lines[1:])}")
