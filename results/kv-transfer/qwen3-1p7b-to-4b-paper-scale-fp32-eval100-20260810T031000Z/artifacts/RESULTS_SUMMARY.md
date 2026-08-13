# Qwen3 1.7B to 4B KV-transfer result

**Decision: DO NOT INTEGRATE into the router.** The selected `k=24` mapper did not clear the full 80% quality gate.

| Metric | Result | Gate | Outcome |
|---|---:|---:|---|
| Next-token top-1 agreement | **65.0%** (95% CI 56.0%-74.0%) | >=80% | **Fail** |
| Mean floor-normalized task retention | **91.2%** | >=80% | Pass |
| Perplexity ratio | **1.238x** | <=1.25x | Pass |
| Attention-output cosine | 0.743 | diagnostic | - |
| Next-token top-5 overlap | 67.4% | diagnostic | - |
| Mapped rollout collapse rate | 99.0% | diagnostic | concerning |

Task detail: HellaSwag 62.4% vs oracle 66.5%, floor-normalized retention 90.1%; PIQA 74.1% vs oracle 76.1%, retention 92.3%.

Latency was skipped by protocol because the top-1 quality gate failed. All raw captures, ten mapper candidates, selection observations, 100 WikiText evaluations, 1,000 HellaSwag evaluations, 1,000 PIQA evaluations, retry diagnostics, plots, and source data are preserved on NFS.
