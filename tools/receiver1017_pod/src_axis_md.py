import json, sys
rows = json.load(open(sys.argv[1]))
name = {"quality_d50q10":"QuALITY-off","longbench2_28k":"LB2-off","zebralogic":"ZebraLogic","deveval":"DevEval","qmsum":"QMSum"}
def st(d):
    if not d or "est" not in d: return "—"
    sig = d["lo"] > 0 or d["hi"] < 0
    return f"{d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" + ("*" if sig else "")
out = []
for M in ("8B", "14B", "32B"):
    out.append(f"\n**Receiver {M}** (natives 1.7B / 4B / {M}; maps 1.7B→{M} and 4B→{M}):\n")
    out.append(f"| eval | 1.7B | 4B | {M} | map 1.7B→{M} | map 4B→{M} | 4B-src − 1.7B-src map | 4B-src map − 4B | 4B-src map − {M} | gap rec. vs 4B |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        a, d = r["acc"], r["diff"]
        k4 = f"map:4B>{M}"
        g = r["gap"].get(f"4B>{M}")
        gs = "n.d." if not g or "note" in g else f"{g['est']:.2f} [{g['lo']:.2f}, {g['hi']:.2f}]"
        cell = lambda k: f"{a[k]['est']:.3f}" if k in a else "pending"
        out.append(f"| {name[r['bench']]} | {cell('1.7B')} | {cell('4B')} | {cell(M)} | {cell(f'map:{M}')} | {cell(k4)} | "
                   f"{st(d.get(f'{k4} − map:{M}'))} | {st(d.get(f'{k4} − 4B'))} | {st(d.get(f'{k4} − {M}'))} | {gs} |")
print("\n".join(out))
