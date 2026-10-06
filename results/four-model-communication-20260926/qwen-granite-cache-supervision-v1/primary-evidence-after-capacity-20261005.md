# Primary Evidence After Capacity — 2026-10-05

This note records external primary-source evidence only. It selects no next study. The current fixed-N pure-KL versus KL + 0.02 normalized-cache-MSE evaluation remains unchanged and unobserved.

## Heo et al. — within-family matched-KV transfer

[Cross-Model KV Cache Transfer in LLM Families](https://arxiv.org/html/2608.03893) (arXiv 2608.03893, August 2026) is restricted to pairs sharing KV-head count and per-head dimension; it is therefore not direct evidence for Qwen-to-Granite tokenizer/architecture transfer. Its strongest measured result is that top-*k* cross-layer source selection was the largest ablation contributor: Qwen3 14B→32B key R² fell from 0.79 at *k*=8 to 0.56 at *k*=1. RoPE-stripped content mapping was needed for reliable length generalization, although coupled mapping was similar at the 1,024-token fit length. A nonlinear MLP improved difficult pairs by 24.3–36.8 HellaSwag retention points but slightly hurt already successful pairs; calibration R² did not predict retention as well as attention-output cosine. This supports treating layer selection and positional treatment as plausible variables, and treating reconstruction fit as insufficient, not as proof that either transfers to the current heterogeneous pair.

## Fu et al. — cache fusion across heterogeneous models

[Cache-to-Cache: Direct Semantic Communication Between LLMs](https://arxiv.org/html/2510.03215) (ICLR 2026; [official code](https://github.com/thu-nics/C2C)) evaluates Qwen, Llama, and Gemma combinations with tokenizer alignment, but its regime is residual **cache fusion** with the receiver cache retained, not pure target-cache handoff. Across held-out generation-accuracy benchmarks it reports 6.4–14.2% higher accuracy than individual models. Its layer oracle finds selected beneficial layers outperform enriching all layers, while harmful-layer enrichment decreases accuracy; learned per-target-layer gates add 3.07% average accuracy. Token alignment is a deterministic decode/re-encode maximal-coverage heuristic, and terminal depth alignment only slightly beat normalized-depth alignment. The documented default is aligned-token feature fusion, so this paper does not establish a need for cross-token mixing in pure replacement.

## Li et al. — direct cross-family handoff

[A Universal Context-Reuse Layer for Cross-Model KV Sharing](https://arxiv.org/html/2608.30963) (arXiv 2608.30963, 31 August 2026) is a recent unreviewed preprint. It is the closest regime: learned transport followed by frozen-target decoding without target native prefill, across stated architecture/tokenizer/scale differences. For Qwen2.5-1.5B→Gemma-2-2B, held-out handoff perplexity was comparable but horizon-dependent: 14.086/14.517/13.642/13.584/14.037 at horizons 1/16/32/128/512 versus native Gemma 14.384/13.842/13.731/13.612/13.574. Thus a translated state can support long continuation, but quality is not uniformly preserved. The paper does not disclose enough mechanism ablation to attribute this result to cross-token mixing, layer selection, positional alignment, or capacity.

No source here permits a quality forecast for the current unseen-N evaluation.
