"""Pre-registered decision (2026-10-19, user: 'if the trained map sucks, debug first: try 16 layers'):
WORKS iff pooled gap recovered over ZebraLogic / QuALITY-think / DevEval-think (first 200) >= 0.25 AND the map beats
GLM-4.7-Flash native (point estimate) on >= 2 of the 3. Reads the plot tool's acc lines from stdin. Prints WORKS/SUCKS."""
import re, sys
rows = {}
for line in sys.stdin:
    m = re.match(r"(\S+)\s+(.+?)\s+acc=([0-9.]+)", line)
    if m and m.group(1) in ("zebralogic", "quality_d50q10_think", "deveval_think"):
        rows.setdefault(m.group(1), {})[m.group(2).strip()] = float(m.group(3))
num = den = wins = 0
for b, d in rows.items():
    a = next((v for k, v in d.items() if k.startswith("Flash native")), None)
    B = next((v for k, v in d.items() if k.startswith("5.3 native")), None)
    mp = next((v for k, v in d.items() if "native" not in k and "chance" not in k), None)
    print(f"{b}: Flash {a} map {mp} 5.3 {B}", file=sys.stderr)
    if None in (a, B, mp):
        print("INCOMPLETE", b, d, file=sys.stderr); print("SUCKS"); sys.exit(0)
    num += mp - a; den += B - a; wins += mp > a
gr = num / den if den else 0.0
print(f"pooled gap recovered {gr:.3f}, map > Flash on {wins}/3", file=sys.stderr)
print("WORKS" if (len(rows) == 3 and gr >= 0.25 and wins >= 2) else "SUCKS")
