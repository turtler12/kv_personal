"""PAIRS: after2 (old eval ids) vs after3 (dataset@think ids): the same steps once ids are renamed; which digests move."""
import collections
import json
import sys

OLD2NEW = {"hellaswag": "hellaswag@off", "piqa": "piqa@off", "arc": "arc@off", "zebralogic": "zebralogic@on",
           "zebralogic_cot": "zebralogic@off"}
for d in ("quality", "contractnli", "bamboo", "longhealth", "longbench2"):
    OLD2NEW |= {f"{d}_off": f"{d}@off", f"{d}_think": f"{d}@on"}
for d in ("deveval", "qmsum", "math500", "bcb"):
    OLD2NEW |= {d: f"{d}@off", f"{d}_think": f"{d}@on"}
for d in ("zebralogic", "quality", "contractnli", "bamboo", "longhealth", "longbench2", "deveval", "qmsum", "math500",
          "bcb"):
    OLD2NEW[f"{d}_traces"] = f"{d}@traces"


def ren(step: str) -> str:
    kind, _, name = step.partition("/")
    return "/".join([kind, *(OLD2NEW.get(s, s) for s in name.split("/"))])


a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in sorted(set(a) & set(b)):
    if "steps" not in a[k]:
        print(k, "IDENTICAL" if a[k] == b[k] else "DIFF")
        continue
    sa = {ren(s): d for s, d in a[k]["steps"].items()}
    sb = b[k]["steps"]
    moved = collections.Counter(s.split("/")[0] for s in sa if s in sb and sa[s] != sb[s])
    same = collections.Counter(s.split("/")[0] for s in sa if s in sb and sa[s] == sb[s])
    print(f"{k}: {len(sa)} vs {len(sb)}; renamed-equal ids {len(set(sa) & set(sb))}; missing {len(set(sa) - set(sb))}, "
          f"extra {len(set(sb) - set(sa))}; digest moved {dict(moved)}; unchanged {dict(same)}")
