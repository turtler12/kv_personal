# Source-cache causal gate amendment

Date: 2026-09-26

The prior exact controls did not isolate source-cache content from structural alignment geometry. The target-zero control removed the mapper's complete output, while wrong-source changed source cache and geometry together.

The amended protocol adds an original-case `zero_source` execution. It zeros source K/V content before the first translator while preserving the original source and target geometry, receiver suffix, frozen checkpoints, and all later route edges. Its transfer trace records `source_cache_intervention=zero_content` on the first edge and `none` afterward. Every other learned execution records `none` on every edge.

Acceptance retains every prior gate and adds:

- Exact `zero_source` success Clopper-Pearson upper bound at most 0.20 for every route and category. The control family error allocation is tightened from `.0125/576` to `.0125/768`.
- Natural paired bootstrap upper bound below zero for `mapped_nll - zero_source_nll` on every route. The previous natural error budget is split equally: `.0125/48` for native retention and `.0125/48` for source-cache benefit.

Both natural executions must use the same frozen labels, target prefix length, suffix input IDs, receiver artifact, and checkpoint chain. Native target-prefix recomputation remains forbidden. Frozen protocol schema v2 prevents pre-amendment evidence from qualifying accidentally.
