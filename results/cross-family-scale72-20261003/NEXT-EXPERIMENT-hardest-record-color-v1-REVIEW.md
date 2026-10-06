# Recommendation after hardest-record-color v1

Run one **frozen-checkpoint diagnostic with native K and V in target layers 0–19 and mapped K and V in layers 20–79**, before another training change. Use the already selected hardest-record-color step-96 checkpoint and all 256 development questions in both original and counterfactual contexts. Obtain the native pairs from an ordinary **full native prefill**. Fix the cut at 20 prospectively; do not search layer cuts or choose a checkpoint using these paired outcomes. This is a diagnostic of a joint cache intervention, with no serving-speed or partial-prefill claim.

This review recomputes the local raw rows. The candidate's terminal result reports rejection at 75/79 gates; its new canonical strict audit was still absent when this review was written. Execution should require the completed independent protocol audit, including a rejected scientific verdict.

## Why this experiment

The hardest-color loss changed **none of the sparse outputs** relative to record-order: saved answer IDs and termination match in all 768 sparse observations across three repeats. All 256 available swapped-source observations also match. Sparse accuracy remains 63, 64, 61 and 60 of 64 at 1K, 2K, 4K and 8K; swapped-source recall remains 62, 61, 61 and 61. Changed-answer swapped-source recall at 4K remains 14/16. Dense mapping alone rescues `dev-202610030-0007-t128-extrapolation-t4096-q5`, creating the new parity failure. That is evidence of numerical sensitivity, not a new sparse accuracy gain.

Against neighbor-margin training, current sparse results contain four rescues and two regressions, leaving eight errors instead of ten. Five of the eight current sparse errors return a preceding-record color; all eight return a color present in the context. Repeated colors make some positional attributions ambiguous. The pattern motivates testing cache behavior, but does not identify a defective layer or channel.

Two completed diagnostics constrain the next hypothesis:

- The full-channel hybrid study scored native/native 506/512, mapped/mapped 490/512, native-K/mapped-V 481/512 and mapped-K/native-V 429/512. Native K rescued 15 mapped failures but regressed 24 successes; native V rescued ten but regressed 71. A joint K/V block intervention is distinct from either unsuccessful channel substitution. These observations came from the older neighbor-margin checkpoint, so their counts are motivation, not predictions for step 96.
- The alignment audit found no distinct-target-ID exact FP32 row collisions across 1,967,456 training and 246,016 development rows. Queried/preceding fact spans had no multiple-source averaging or early endpoints. Lookahead existed, but did not explain most errors. This weakens that specific alignment-collapse explanation; it does not establish feature sufficiency or rule out BF16 collisions.

Native attention-response cosine matching was already tested at all 80 layers and answer/EOS positions. Its loss fell, but sparse aggregate accuracy stayed 246/256, with two rescues and two regressions against neighbor-margin. Another attention-loss coefficient, output-distillation term, or negative sweep lacks a stronger discriminator today. This does **not** prove all loss designs are exhausted. Likewise, a cross-token mapper may help, but source KV already contains causal context and no measured exact alignment collision compels that architecture. The fixed cache splice tests a concrete change without a new optimization confound.

## Smallest implementation route

Reuse the frozen runtime, mapper, tokenizers, placement and cache helpers. The tokenwise translator in `cross_family_prefill.py:CacheTranslator.features/forward` combines a selected source layer and the first source layer; `cross_family_optimized.py:FoldedCacheTranslator` preserves that structure. Build mapped caches through the existing path, retaining its precision and RoPE/GQA handling.

Adapt the completed hybrid diagnostic's ordinary full native prefix forward and cache-pair validator. Splice its **already rotated** native K/V pairs 0–19 with mapped pairs 20–79, using the existing `pairs`/`dynamic` helpers for fresh per-suffix clones. The suffix traverses all 80 layers. No early-exit hook, custom attention, positional rotation or grouped-query logic is needed. Unmixed native/mapped outputs must match the completed candidate's exact saved anchors. Full prefill here is intentional and must remain explicit in metadata.

Layers 0–19 are a fixed quarter-layer hypothesis, **not a location inferred from the failures**. A future partial-prefill runtime could in principle compute this prefix of layers without later layers; obtaining a later native block would also require its predecessors. Under the existing 27/27/26 placement these first 20 target layers reside on GPU 1. Neither that observation nor this full-prefill diagnostic establishes attainable latency.

## Controls, cost and decision

Measure rescues **and regressions** relative to the current mapped baseline, per length and context, including native-correct and native-incorrect strata. Run all successes as well as failures. Retain saved answer IDs, actual EOS IDs, finite/geometry checks, and explicit records of native prefix work. Native/native and mapped/mapped anchors must reproduce the bound completed evaluation. A new hybrid result must not be labeled as an unchanged production transfer arm.

The native early block creates an additional route for prefix information. Use five arms in each context: native/native, mapped/mapped, native-first-20 plus mapped-upper-60, the same hybrid with **literal source features zeroed** before mapping, and native-first-20 with **literal upper K/V zeros**. That is 256 × two contexts × five arms = 2,560 requests. Add 256 source-only swaps using native-original lower layers and mapped-counterfactual upper layers; score against both original and counterfactual answers. Total: **2,816 requests**. Swapping both paths is already covered by the counterfactual context and cannot replace the source-only test. Report source-zero or swapped-source failures plainly; never selectively hide the native path to recover the old gates.

Training compute is zero. Diagnostic compute includes full native and source prefix captures plus 2,816 suffix decodes; caches may be reused across quality arms only through fresh clones. Retain the three target GPUs and one source/mapper GPU. The diagnostic cannot demonstrate preserved speed. Current native/sparse median times are 252.53/129.26, 513.37/178.75, 1039.34/285.66 and 2178.44/517.02 ms from 1K through 8K. The 8K difference is about 1.66 seconds, but 20 layers being 25% of layer count is **not a measured 25% latency estimate**. Only a later, separately approved partial-prefill implementation could test whether any quality benefit survives a full fresh-source/cold-metadata-to-first-logit timing budget; it must include all extra target work and preserve placement. No such implementation is proposed for this diagnostic.

If the fixed splice shows no useful net rescue, do not turn it into a layer sweep. If it helps but source-zero/native-only controls also recall well, interpret it as native-prefix assistance, not improved transfer or proof of a mapper defect. A useful gain with retained source dependence would motivate a separately preregistered study of early-layer joint cache fidelity; it still does not establish a trainable mapper solution or a fast runtime. Existing dense/sparse parity, all 79 acceptance gates and independent final admission remain unchanged. No final data, development-label training, selector tuning or gate relaxation is justified.

These are adaptive synthetic eight-record recall observations, with eight shared factsets per length and all 1K–8K lengths trained. Questions and cross-length outcomes are dependent; record-order training also lacks a matched-compute control. Prior evaluation producers omit terminal EOS IDs. The proposed intervention does not remove those historical limitations.

## Evidence binding

- Current paired rows: `remote-evidence/hardest-record-color-evaluation-v1/development/paired-rows.jsonl`, SHA256 `e7da08088a69c4f67f2fff9182f250603c0d0f2cfe3b20999ce4a2a2e64f4bda`.
- Record-order paired rows: `remote-evidence/record-order-evaluation-v2/development/paired-rows.jsonl`, SHA256 `6faaec9e75fd7e36fd559f4140b58307fcf51ffb8533f8a630dde9892313cf4f`.
- Attention-response paired rows: SHA256 `766859af42e54eaf9c8157bf3e38aa4d409f1e06a2e7fbd0e1506432dd700f5f`.
- Selected step-96 checkpoint: SHA256 `e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425`; no checkpoint payload was opened for this review.
- Mechanism/history: `DIAGNOSTIC-neighbor-kv-hybrid-v1-RESULTS.md`, `ALIGNMENT-IDENTIFIABILITY-RESULTS.md`, `DEVELOPMENT-attention-response-v1-RESULTS.md`, and prospective plans v11–v13. The bound alignment RESULT is SHA256 `97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec`.
- Control implementation: `research/router/research/real_kv_transfer/cross_family_scale_eval.py:evaluate_one` (source-zero and source-only counterfactual semantics); native/mapped cache validation and cloning pattern: `diagnostic_neighbor_kv_hybrids_v2.py` and `cross_family_prefill.py:pairs/dynamic`.

No experiment, source modification, remote action, private tensor access or final-data access was performed for this recommendation.
