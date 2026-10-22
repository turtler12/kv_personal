"""PAIRS: the dataset x think registry reproduces every old eval spec (all fields but id / thinking -> dataset / think)."""
import json
import sys

from kvt.config.keys import plain
from kvt.config.load import load_evals

OLD2NEW = {"hellaswag": "hellaswag@off", "piqa": "piqa@off", "arc": "arc@off", "zebralogic": "zebralogic@on",
           "zebralogic_cot": "zebralogic@off"}
for d in ("quality", "contractnli", "bamboo", "longhealth", "longbench2"):
    OLD2NEW |= {f"{d}_off": f"{d}@off", f"{d}_think": f"{d}@on"}
for d in ("deveval", "qmsum", "math500", "bcb"):
    OLD2NEW |= {d: f"{d}@off", f"{d}_think": f"{d}@on"}
for d in ("zebralogic", "quality", "contractnli", "bamboo", "longhealth", "longbench2", "deveval", "qmsum", "math500",
          "bcb"):
    OLD2NEW[f"{d}_traces"] = f"{d}@traces"
old = json.load(open(sys.argv[1]))["evals"]
reg = load_evals()
assert sorted(OLD2NEW.values()) == sorted(reg.evals), sorted(set(reg.evals) ^ set(OLD2NEW.values()))
bad = 0
for o, n in OLD2NEW.items():
    a = dict(old[o])
    spec = reg.evals[n]
    b = {**plain(spec), "protocol": spec.protocol(), "thinking": spec.thinking}
    for k in ("id", "dataset", "think"):
        b.pop(k)
    a.pop("id")
    for k in ("group", "output", "input"):              # plot tags, never hashed (output: zebralogic short -> long)
        a.pop(k, None)
        b.pop(k, None)
    if a != b:
        bad += 1
        print("DIFF", o, n, {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)})
print("checked", len(OLD2NEW), "diffs", bad)
print("datasets", dict(reg.datasets))
