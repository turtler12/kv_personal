# Qwen2.5 3B→72B transfer benchmark observations

## Scope and protocol

This report joins four frozen arms: native Qwen2.5 3B, native 7B, the frozen 3B→72B transfer recipe (`sink1 + anchor128`), and native 72B. The full quality campaign contains 5,560 scored cases per arm across 12 benchmarks. Performance uses 30 measured repetitions after five warmups at 2K, 8K, and 16K context with 32 decoded tokens. The context-quality extension uses five deterministic synthetic needle cases per length. Hidden-state diagnostics use three paired failed synthetic needle cases at 2K, 8K, and 16K, so those mechanism findings are exploratory rather than population estimates.

## Executive result

The frozen transfer recipe is a strong prefill-latency optimization relative to native 72B, but it is not a broad quality improvement over native 3B or 7B. Overall quality is 0.348 for transfer, versus 0.450 for 3B, 0.490 for 7B, and 0.586 for 72B. The desired claim that transfer generally beats the middle and small model is rejected by this campaign. Its statistically supported wins over both 3B and 7B are task-specific: ContractNLI and ZebraLogic.

## TTFT and quality frontier

At 2K, 8K, and 16K, cold transfer TTFT is 223, 393, and 683 ms. Native 72B is 562, 2,226, and 4,981 ms, giving 2.52×, 5.66×, and 7.29× cold speedups. If the 3B source prefill has already been paid, transfer TTFT is 192, 258, and 358 ms, giving 2.92×, 8.64×, and 13.91× speedups over native 72B.

The comparison to smaller native models is different. Transfer remains slower than native 3B under both accounting conventions at every measured context. It remains slower than native 7B under cold accounting. Under sunk-source accounting it is effectively tied but slightly slower at 8K, then crosses over at 16K: 358 ms for transfer versus 566 ms for native 7B, a 1.58× speedup. This crossover is operationally meaningful only when the source prefill is genuinely reusable or otherwise already paid.

The speedup grows with context because native 72B must prefill the entire sequence, while transfer moves most prefix work to 3B. At the same time, transfer does not eliminate target-side work. At 16K its p50 cold path contains 325 ms of source prefill, 89 ms of mapping/transfer, 66 ms of native sink refresh, and 203 ms of native anchor plus first-token work.

## Decode throughput and memory

Decode throughput confirms that this is mainly a prefill optimization. Transfer decode is 13.94, 13.19, and 12.12 tokens/s from 2K to 16K, within roughly 3.5% to 4.4% of native 72B. Once decoding starts, both paths are dominated by the 72B target.

The latency gain is not a memory gain. Peak allocated memory summed across participating GPUs is approximately 155, 190, and 236 GiB for transfer, compared with 138, 145, and 155 GiB for native 72B. Transfer simultaneously carries the source model, target model, source cache, mapped cache, and target-side cache. At 32,736 tokens, the transfer run OOMed during the 3B source prefill on its H100 80GB source GPU. Native 3B, 7B, and 72B completed at that near-limit length with p50 TTFT of 867 ms, 1,432 ms, and 11,874 ms respectively.

## Benchmark heterogeneity

Transfer is highly task-dependent:

- ContractNLI: 0.604 transfer versus 0.188 for 3B and 0.342 for 7B. Paired gains are +0.416 and +0.262, with both 95% intervals above zero.
- ZebraLogic: 0.400 transfer versus 0.140 for 3B and 0.290 for 7B. Paired gains are +0.260 and +0.110, with both 95% intervals above zero.
- QuALITY: 0.692 transfer versus 0.678 for 3B and 0.746 for 7B. The small positive difference from 3B is inconclusive, while transfer is significantly below 7B.
- LongBench v2: 0.351 transfer versus 0.309 for 3B and 0.443 for 7B. The apparent gain over 3B is inconclusive and the result is below 7B.
- RULER: 0.057 transfer versus 0.967 for 3B and 0.977 for 7B, the largest observed regression.
- MRCR: 0.086 transfer versus 0.221 for 3B and 0.287 for 7B.
- ARC-Challenge: 0.256 transfer versus 0.830 for 3B and 0.894 for 7B.

This pattern argues against using a pooled average alone to tune or select a mapper. The recipe appears to preserve or enhance some classification and structured-reasoning behaviors while severely damaging exact retrieval and several knowledge/reasoning tasks.

## Context-quality stress test

On the deterministic synthetic needle extension, transfer F1 is 0.0 at 2K, 8K, 16K, and 32K. Native 3B scores 1.0 at those lengths, native 7B scores 1.0, 1.0, 0.933, and 0.633, and native 72B scores 0.867, 0.867, 0.800, and 0.733. Transfer responses often emit a plausible but incorrect digit sequence and then attempt to correct or explain it, rather than failing to generate. At 64K, transfer OOMs while the native 3B and 7B arms retain F1 of 0.733 and 0.800. These are repository-style synthetic stress tests, not official RULER scores.

## Hidden-state mechanism observations

The paired captures show a useful distinction between broad representational similarity and exact token-level fidelity.

- Mean hidden cosine falls monotonically across sampled target layers, from 0.966 at layer 0 to 0.778 at layer 7. Linear CKA remains high, generally 0.90 to 1.00. The mapped and native representations therefore retain a similar global geometry even while individual token vectors rotate away from their native directions.
- Key vectors are especially well preserved: mean cosine declines only from 0.998 to 0.936 across the sampled layers. Value vectors degrade much more, from 0.984 to 0.774. Key and value norm ratios remain close to 1.0, indicating that direction and content alignment, not simple magnitude collapse, is the main mismatch.
- Context amplifies output divergence. From 2K to 16K, hidden cosine falls from 0.911 to 0.868 and key cosine from 0.970 to 0.961. The larger change is at the logits: cosine falls from 0.940 to 0.530 to 0.366, KL divergence rises from 0.286 to 1.474 to 3.847, and top-1 agreement falls from 0.875 to 0.750 to 0.688.
- The mapped representation spectrum is more concentrated. Its first component explains 41.4% of the sampled variance versus 31.9% for native. This is consistent with an over-compressed or overly dominant shared direction, although three cases are not enough to establish causality.

Together these observations suggest that high KV cosine, especially high key cosine, is insufficient for downstream fidelity. Small late-layer and value-direction errors can compound through the target stack and become much larger logit errors as context grows. Mapper evaluation should therefore include value alignment, late-layer hidden alignment, logit KL/top-1 agreement, retrieval stress tests, and error-conditioned slices rather than relying on average KV reconstruction alone.

## Limitations

The full benchmark quality comparisons are decision-grade within the frozen campaign, but the context-quality and hidden-state extensions are smaller diagnostics. The needle extension has five cases per length and frequent 32-token generation truncation, although scoring extracts the expected numeric atoms. Hidden diagnostics cover only three failed cases and eight sampled layers, with no attention tensors captured. The memory figures are peak allocated bytes summed across participating GPUs and should not be interpreted as a single-device requirement. No claims should be made beyond the pinned model revisions, frozen mapper, hardware layouts, and accounting conventions recorded in the artifacts.
