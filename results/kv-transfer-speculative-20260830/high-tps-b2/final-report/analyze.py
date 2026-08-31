#!/usr/bin/env python3
"""Recompute the B2 publication summary from immutable, existing JSON artifacts."""
from __future__ import annotations
import hashlib, json, math, random, statistics
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEED=20260831
BOOTSTRAPS=10_000
SOURCES={
 "bf16": ROOT/"long-decode/bf16-target-confirmation-k32-full.json",
 "bf16_nll": ROOT/"long-decode/bf16-target-confirmation-k32-full-target-nll.json",
 "fp8": ROOT/"long-decode/confirmation-k64-full.json",
 "fp8_nll": ROOT/"long-decode/confirmation-k64-full-target-nll.json",
 "fp8_k32": ROOT/"long-decode/confirmation-k32-control.json",
 "fp8_k32_nll": ROOT/"long-decode/confirmation-k32-control-target-nll.json",
 "ablation14b": ROOT/"scale/14b-to-32b-fp8-selection8.json",
 "ablation14b_nll": ROOT/"scale/14b-to-32b-fp8-selection8-target-nll.json",
 "ablation14b_blend": ROOT/"scale/14b-blend-0p75.json",
 "ablation14b_blend_nll": ROOT/"scale/14b-blend-0p75-target-nll.json",
 "prompts": ROOT/"prompts/long-confirmation-8k-prompts.txt",
 "prompt_manifest": ROOT/"prompts/long-confirmation-manifest.json",
}
NAMES={"native_draft_greedy":"Native 8B", "mapped_cache_approximate_speculative":"Mapped 8B→32B", "native_target_greedy":"Native 32B"}

def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def q(xs,p):
 xs=sorted(xs); x=(len(xs)-1)*p; lo=int(x); hi=min(lo+1,len(xs)-1); return xs[lo]+(xs[hi]-xs[lo])*(x-lo)
def boot(values, fn=statistics.mean):
 rng=random.Random(SEED); n=len(values)
 reps=[float(fn([values[rng.randrange(n)] for _ in range(n)])) for _ in range(BOOTSTRAPS)]
 return {"low":q(reps,.025),"high":q(reps,.975),"confidence":0.95,"resamples":BOOTSTRAPS,"seed":SEED}
def prefix(a,b):
 n=0
 for x,y in zip(a,b):
  if x!=y: break
  n+=1
 return n

def nll_map(path):
 d=load(path); out=defaultdict(dict)
 for r in d["rows"]: out[r["arm"]][(r["prompt_index"],r["repetition"])]=float(r["target_nll"])
 return out

def summarize(run_path,nll_path,label):
 d=load(run_path); nl=nll_map(nll_path); by=defaultdict(list)
 for r in d["results"]: by[r["arm"]].append(r)
 lookup={a:{(r["prompt_index"],r["repetition"]):r for r in rs} for a,rs in by.items()}
 arms={}
 for arm,rs in by.items():
  totals=[float(r["total_latency_ms"]) for r in rs]; ttft=[float(r["ttft_ms"]) for r in rs]; tps=[float(r["committed_tokens_per_second"]) for r in rs]
  nlls=list(nl.get(arm,{}).values())
  m={"display_name":NAMES.get(arm,arm),"runs":len(rs),"total_latency_ms":{"median":statistics.median(totals),"bootstrap_ci":boot(totals,statistics.median)},"ttft_ms":{"median":statistics.median(ttft),"bootstrap_ci":boot(ttft,statistics.median)},"effective_tps":{"median":statistics.median(tps),"bootstrap_ci":boot(tps,statistics.median)}}
  if nlls: m["target_nll"]={"mean":statistics.mean(nlls),"bootstrap_ci":boot(nlls)}
  if arm=="mapped_cache_approximate_speculative":
   acc=sum(int(r["draft_accepted"]) for r in rs); prop=sum(int(r["draft_proposed"]) for r in rs)
   m["acceptance"]={"accepted":acc,"proposed":prop,"rate":acc/prop if prop else None}
   for ref,key in (("native_draft_greedy","native_8b"),("native_target_greedy","native_32b")):
    if ref not in lookup: continue
    pairs=[]
    for r in rs:
     k=(r["prompt_index"],r["repetition"]); rr=lookup[ref][k]
     pairs.append({"prompt_index":k[0],"repetition":k[1],"exact":r["token_ids"]==rr["token_ids"],"common_prefix_tokens":prefix(r["token_ids"],rr["token_ids"]),"latency_ratio":float(rr["total_latency_ms"])/float(r["total_latency_ms"]),"tps_ratio":float(r["committed_tokens_per_second"])/float(rr["committed_tokens_per_second"])})
    m[f"comparison_to_{key}"]={"exact_runs":sum(p["exact"] for p in pairs),"total_runs":len(pairs),"common_prefix_tokens":{"mean":statistics.mean(p["common_prefix_tokens"] for p in pairs),"median":statistics.median(p["common_prefix_tokens"] for p in pairs),"per_prompt":[p["common_prefix_tokens"] for p in pairs],"bootstrap_mean_ci":boot([p["common_prefix_tokens"] for p in pairs])},"paired_latency_ratio":{"geometric_mean":math.exp(statistics.mean(math.log(p["latency_ratio"]) for p in pairs)),"median":statistics.median(p["latency_ratio"] for p in pairs),"per_prompt":[p["latency_ratio"] for p in pairs],"bootstrap_geometric_mean_ci":boot([p["latency_ratio"] for p in pairs],lambda x:math.exp(statistics.mean(map(math.log,x))))},"paired_tps_ratio":{"geometric_mean":math.exp(statistics.mean(math.log(p["tps_ratio"]) for p in pairs)),"median":statistics.median(p["tps_ratio"] for p in pairs)}}
    if arm in nl and ref in nl:
     keys=sorted(set(nl[arm]) & set(nl[ref])); ref_minus_mapped=[nl[ref][k]-nl[arm][k] for k in keys]
     m[f"comparison_to_{key}"]["paired_target_nll_difference"]={"direction":"reference_minus_mapped; positive favors mapped","mean":statistics.mean(ref_minus_mapped),"per_prompt":ref_minus_mapped,"bootstrap_mean_ci":boot(ref_minus_mapped),"mapped_minus_reference_mean":-statistics.mean(ref_minus_mapped)}
  arms[arm]=m
 return {"label":label,"prompt_count":d["prompt_count"],"tokens_per_continuation":d["max_new_tokens"],"repetitions":d["repetitions"],"target_model":d["target_model"],"draft_model":d["draft_model"],"mapping":{"mode":d["mapping_mode"],"semantics":"normalized-depth nearest-layer KV copy" if d["mapping_mode"]=="direct" else d["mapping_mode"],"uses_learned_mapper_coefficients":False if d["mapping_mode"]=="direct" else None,"uses_mapping_alpha":False if d["mapping_mode"]=="direct" else None,"recorded_alpha_metadata":d["mapping_alpha"],"mapper_sha256_metadata":d["mapper_sha256"],"proposal_length":d["proposal_length"],"proposal_schedule":d["proposal_schedule"],"repair_suffix_tokens":d["repair_suffix_tokens"]},"arms":arms}

def main():
 for p in SOURCES.values():
  if not p.is_file(): raise FileNotFoundError(p)
 summary={"schema_version":"kv-transfer-b2-final-report/v1","generated_by":"analyze.py","bootstrap":{"method":"nonparametric prompt/run resampling; percentile interval","seed":SEED,"resamples":BOOTSTRAPS},"headline":summarize(SOURCES["bf16"],SOURCES["bf16_nll"],"BF16 32B verifier, 256-token continuations"),"supporting":{"fp8_8b_to_32b":summarize(SOURCES["fp8"],SOURCES["fp8_nll"],"FP8 32B verifier, 256-token continuations"),"fp8_k32_mapped_control":summarize(SOURCES["fp8_k32"],SOURCES["fp8_k32_nll"],"FP8 k=32 mapped-only control"),"fp8_14b_to_32b":summarize(SOURCES["ablation14b"],SOURCES["ablation14b_nll"],"14B→32B FP8, 64-token continuations"),"fp8_14b_blend075":summarize(SOURCES["ablation14b_blend"],SOURCES["ablation14b_blend_nll"],"14B→32B FP8 blend α=0.75")},"provenance":{k:{"path":str(p.relative_to(ROOT)),"sha256":sha(p),"bytes":p.stat().st_size} for k,p in SOURCES.items()},"definitions":{"effective_tps":"Saved committed continuation tokens divided by end-to-end request latency.","paired_latency_ratio":"Reference latency divided by mapped latency on the same prompt; >1 favors mapped.","target_nll":"Mean per-token negative log likelihood of the saved continuation under the pinned target model; lower is better and is not a human-quality measurement.","common_prefix":"Number of equal token IDs from the start of two saved continuations before first mismatch."},"caveats":["Mapped-cache output is approximate, not exact target decoding.","The BF16 mapped arm matches native 32B exactly in 0/8 runs.","Target NLL is a model-relative likelihood proxy and must not be interpreted as human quality.","The headline has only eight prompts and one run per prompt; percentile bootstrap intervals are correspondingly unstable and do not capture prompt-population or systems drift.","Timing arms share prompts but were measured sequentially; ratios do not remove thermal, scheduling, or runtime-order effects.","FP8 and 14B results use different targets and/or continuation lengths, so they are supporting ablations rather than direct headline comparisons."]}
 out=HERE/"summary.json"; out.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
 print(f"wrote {out} ({sha(out)})")
if __name__=="__main__": main()
