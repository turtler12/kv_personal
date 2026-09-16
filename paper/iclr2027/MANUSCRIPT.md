# Cross-Model KV-Cache Transfer: When Representation Alignment Fails to Preserve Generation

## Abstract

See `ABSTRACT.md`.

## 1. Introduction

Cross-model KV-cache transfer promises to avoid repeated prefill when routing an active context between language models. We ask three questions: can mapped caches preserve native-target trajectories, which diagnostics predict failure, and do quality gains survive end-to-end serving overhead?

**Contributions.** (1) A controlled evaluation protocol separating cache plumbing, representation mismatch, behavioral fidelity, and runtime integration. (2) Evidence that one-step agreement and representation cosine can substantially overstate rollout fidelity. (3) Causal hidden-state and layer-replacement experiments that localize the bottleneck. (4) End-to-end comparisons showing that current mapped transfer does not improve latency even where conventional speculative decoding does.

## 2. Related Work

Cover prefix caching, heterogeneous serving and routing, speculative decoding, representation alignment, model stitching, and activation/KV compression. Every comparison must distinguish exact cache reuse, approximate transfer, and proposal-only use.

## 3. Method and Evaluation Protocol

### 3.1 Transfer settings

Describe Qwen3 cross-scale and same-geometry pairs, normalized-depth layer matching, K/V mapping, hidden-state bridges, and mapped-cache proposal paths.

### 3.2 Controls

Include native source and target, exact target-cache reinjection, direct injection, conventional vLLM speculative decoding, and exact hidden-state oracle arms.

### 3.3 Metrics

Report next-token top-1, forced KL32, exact rollout prefix, downstream task retention, native-target acceptance, TTFT, committed tokens/s, total latency, transferred bytes, and peak VRAM. Report prompt-level confidence intervals and exact-output rates.

### 3.4 Claim policy

Approximate-verifier acceptance is never native-target acceptance. Quality or decode-throughput improvement is never described as an end-to-end latency win. Speedups always name model, quantization, context, proposal length, prompt count, and accounting convention.

## 4. Results

### 4.1 Static KV mapping preserves coarse quality but loses trajectories

Qwen3-1.7B→4B reaches 0.65 next-token agreement and 0.912 task retention, but free rollouts share only 2.45 initial tokens on average. Larger rank, FP64 conditioning, and more diverse calibration do not clear frozen promotion gates.

### 4.2 Cosine similarity does not predict restartability

At boundary 12, the exact hidden-state oracle recovers 89.1% of the KL gap and reaches 0.9375 top-1. The learned bridge has approximately 0.99 held-out hidden-state cosine but negative KL-gap recovery and 0.4792 top-1.

### 4.3 Damage is distributed and value-heavy

At least 24 of 36 target layers are required for 80% KL recovery in the causal replacement sweep. Values are less linearly predictable and more causally important than keys.

### 4.4 End-to-end systems results

Literal KV transfer is functional but slower. Exact same-geometry 8K mapped speculation reaches 9.57 committed tok/s versus 26.37 natively. The conventional 8B→32B-AWQ vLLM control preserves exact outputs on 12/12 prompts and achieves 1.217× geometric-mean speedup, establishing a positive runtime control without attributing its gain to KV transfer.

## 5. Analysis

The evidence supports a mismatch between representation regression objectives and autoregressive trajectory preservation. Discuss why small per-step errors compound, why V errors dominate, why early exact restart is feasible but economically weak, and why proposal acceptance alone cannot establish a serving win.

## 6. Limitations

Model-family coverage is narrow. Several latency studies use small prompt sets. Negative results apply to tested mappings and runtimes, not all possible transfer methods. Human preference evidence is incomplete. Hardware and quantization affect economics. No current result establishes an end-to-end KV-transfer latency improvement.

## 7. Reproducibility

Reference frozen protocols, model revisions, sample manifests, artifact hashes, bootstrap seeds, report generator, and the passing test suite. Include exact commands and distinguish retained H100 evidence from locally regenerated reports.

## 8. Ethics and Broader Impact

Faster serving could reduce compute, but approximate state transfer can silently alter outputs. Deployments should expose fidelity thresholds, fall back to native prefill, and avoid using weak one-step proxies as safety guarantees.

## 9. Conclusion

Cross-model caches can retain coarse task information while failing to preserve generation. Progress requires rollout-aware objectives, native-target verification, and end-to-end economics rather than representation similarity alone.
