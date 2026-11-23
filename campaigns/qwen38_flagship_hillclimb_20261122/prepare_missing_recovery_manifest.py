#!/usr/bin/env python3
"""Build the fixed four-cell high-context recovery manifest from audited gaps.

This command is planning-only. It preserves audited provider/result identities, orders
IDs by the executable schema-v2 lock, and attaches conservative token ceilings from
existing KVT plan-v2 artifacts. It never opens a model or executes pipeline work.
"""
from __future__ import annotations
import argparse, hashlib, json
from collections.abc import Mapping
from pathlib import Path

FORMAT = "qwen38-high-context-missing-recovery-v1"
TARGETS = (
    ("parity_mrcr200@off", "map:task_deveval_qwen38_frozen", 32),
    ("parity_longbench2_200@off", "map:sup1k_s2_tok", 96),
    ("parity_longbench2_200@off", "map:task_deveval_qwen38_frozen", 200),
    ("parity_mrcr200@off", "native:receiver", 103),
)

class ManifestError(ValueError): pass

def load(path: Path):
    value=json.loads(path.read_text())
    if not isinstance(value, Mapping): raise ManifestError(f"{path}: expected object")
    return value

def locked(lock, eval_id):
    if lock.get("schema_version") != 2 or lock.get("selection",{}).get("kind") != "pair_items_of":
        raise ManifestError("requires executable schema-v2 pair_items_of lock")
    rows=lock.get("evals",{}).get(eval_id,{}).get("items")
    if not isinstance(rows,list): raise ManifestError(f"lock lacks {eval_id}")
    return [row["id"] for row in rows]

def plan_tokens(plans):
    out={}
    for path in plans:
        plan=load(path)
        if plan.get("format") != "kvt-plan-v2": raise ManifestError(f"{path}: not kvt-plan-v2")
        for step in plan.get("steps",[]):
            args=step.get("args",{})
            if step.get("kind")=="eval" and step.get("extent",{}).get("phase")=="full":
                key=(args.get("eval"),args.get("arm")); tokens=args.get("tokens")
                if isinstance(tokens,int): out[key]=tokens
    return out

def build(gaps_path, lock_path, plans, root_fallbacks):
    gaps, lock=load(gaps_path), load(lock_path); ceilings=plan_tokens(plans)
    indexed={(c.get("eval_id"),c.get("arm")):c for c in gaps.get("cells",[]) if isinstance(c,Mapping)}
    cells=[]
    for eval_id,arm,count in TARGETS:
        cell=indexed.get((eval_id,arm))
        if cell is None: raise ManifestError(f"missing audited cell {eval_id} {arm}")
        wanted=set(cell.get("missing_ids",[])); ids=[x for x in locked(lock,eval_id) if x in wanted]
        if len(ids)!=count or len(wanted)!=count: raise ManifestError(f"{eval_id} {arm}: expected {count} missing IDs")
        root=cell.get("root") or root_fallbacks.get((eval_id,arm))
        base=cell.get("base")
        result_key=Path(base).stem if isinstance(base,str) else None
        tokens=ceilings.get((eval_id,arm))
        if not isinstance(tokens,int): raise ManifestError(f"no plan token ceiling for {eval_id} {arm}")
        cells.append({"eval_id":eval_id,"arm":arm,"provider":cell.get("provider"),"root":root,
          "result":base,"result_key":result_key,"missing_count":count,"missing_ids":ids,
          "chunks":[{"index":0,"count":count,"max_tokens":tokens,"ids":ids}],
          "token_basis":"existing kvt-plan-v2 full-cell ceiling",
          "split_placement":{"source_devices":["cpu"],"receiver_devices":["cuda:0"]} if arm.startswith("map:") else {},
          "split_placement_feasible": True})
    return {"format":FORMAT,"schema_version":1,"gap_report":str(gaps_path.resolve()),
      "gap_report_sha256":hashlib.sha256(gaps_path.read_bytes()).hexdigest(),"item_lock":str(lock_path.resolve()),
      "item_lock_sha256":hashlib.sha256(lock_path.read_bytes()).hexdigest(),"cell_count":4,
      "missing_id_count":sum(c[2] for c in TARGETS),"cells":cells}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--gaps",type=Path,required=True); ap.add_argument("--item-lock",type=Path,required=True)
    ap.add_argument("--plan",type=Path,action="append",required=True); ap.add_argument("--output",type=Path)
    a=ap.parse_args(); payload=build(a.gaps,a.item_lock,a.plan,{})
    text=json.dumps(payload,indent=2,sort_keys=True)+"\n"
    if a.output: a.output.write_text(text)
    else: print(text,end="")
if __name__=="__main__": main()
