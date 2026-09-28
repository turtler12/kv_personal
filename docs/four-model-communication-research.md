# Research limits for the four-model experiment

The current experiment tests complete receiver-cache construction from source KV,
with native receiver prefill used only for offline supervision and named reference
arms. This is stricter than the three related methods reviewed below. Their reported
results do not establish a 0.02-nat continuation gap for this implementation.

- [Cache-to-Cache](https://arxiv.org/html/2510.03215) combines source and receiver
  caches with learned fusion and layer gates. It uses 500,000 OpenHermes2.5 samples
  and supports heterogeneous model families, but requires the receiver's own prefix
  cache. Its task-accuracy gains establish cache enrichment, not full source-only
  replacement.
- [Mixture-of-Translators](https://arxiv.org/html/2607.28979) uses cross-attention
  translators and target-trajectory correction. Its cache-replay appendix explicitly reconstructs
  receiver context through target replay, including native computation at untranslated
  layers. Its OpenWebText training uses 500 steps, batch four and four accumulation
  steps. Sparse replay is a compute tradeoff, not absence of receiver prefix work.
- [Latent Cache Flow](https://arxiv.org/html/2605.22863) uses a compact nonlinear
  latent fuser and a gated receiver residual. It also consumes the receiver cache.
  Its accuracy results do not certify replacing every receiver layer's KV with a
  source-only prediction.

The useful common evidence is for substantially larger data, target behavior
supervision, and nonlinear layer interactions. Our 48-document training set is only
an architecture screen. Any receiver-side repair experiment must explicitly report
that computation and receive a separate protocol; it cannot be labeled a passing
source-only route.
