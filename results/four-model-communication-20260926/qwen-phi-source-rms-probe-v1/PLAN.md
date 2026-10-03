# Qwen-to-Phi source key magnitude diagnostic

## Question and limits

Does retaining the sender's original per-token, per-head key magnitude improve
prediction of receiver cache content? This is a representation diagnostic on
historically exposed TRAIN articles, not receiver inference or route quality.
A positive result would support an auxiliary sender signal captured during
prefill. It would not establish improvement from the existing KV cache alone.

The accepted token-endpoint intervention was negative on both splits
(`qwen-phi-token-alignment-probe-v1/independent-acceptance-v1.json`, SHA256
`e8de46299e801dc4ad748b537d252b52e3203442d95be021871e6605ef22123b`).
Retain overlap alignment. Previous layer selection, companion features and
supervised initialization failed their functional receiver gates. Raw source
features outperform the trained latent in the earlier recoverability probe;
the remaining source information and learned compression are not equivalent.

Code inspection rules out missing rotary handling: `cache_to_content` already
inverse-rotates keys and `content_to_cache` applies receiver RoPE once. Qwen3
normalizes each projected key head before rotary embedding; Phi3 does not.
This suggests testing key magnitude explicitly. The pre-normalization boundary
in HeteroFold Appendix B.1 (https://arxiv.org/html/2609.32259v1) is motivation,
not evidence of success for this route. Qwen's learned channel weights remain
in every arm; this is not an architecture-neutral raw-key representation.

## Frozen data, capture boundary and precision

Reuse the same 128 Qwen-to-Phi TRAIN cases, 32 FIT / 32 SELECTION / 64 OUTER,
eight existing probe positions per article, and frozen primary-monotone source
map plus layer-zero anchor. Cases SHA256
`25418e12fe9db85542dee547f19d6cdc8f5b75ce8e1797821db2af8d3c68fa6d`;
sample manifest SHA256
`5f1cc87c8c2f3e2916c1152424185cf8ae9a27cfb39f1b8d8b1553853aa13602`.
OUTER is held out within the experiment but previously exposed; it is not fresh
DEV. Bind accepted source and target physical identities before/after; do not
rehash historical tensor files or transport tensors.

Use the same accepted `SourceRuntime` model/snapshot, FP16 weights and FP16
eager execution, prefix IDs and rendering as the historical source captures.
Do not substitute the receiver's FP16-load/FP32-execution domain. Load only
Qwen; no target model, target prefill, optimizer, generated continuation or
new DEV. Bind runtime/model/config identities and parameter dtype/version
manifests before/after. Every layer hook must fire exactly once per prefix.

Hook the input and output of each Qwen `k_norm` (equivalently its preceding
`k_proj` output reshaped to heads). For raw key u, compute
`d = sqrt(mean(float32(u)**2, head_dim) + frozen_epsilon)`.
Record finite positive d per source layer/token/head, frozen gamma and the
native normalization order: FP32 variance/rsqrt, cast the normalized key back
to FP16, then multiply FP16 gamma. Source shapes are 36 layers, 8 key heads,
128 dimensions per head; packed K+V width2048. Phi targets are 32 layers,
32 heads x96 dimensions per K/V half, packed width6144.

Before scoring anything, require all128 fresh source forwards to reproduce
their bound historical cache content. For every layer and K/V half require
normalized RMS error <=.002 and maximum absolute error divided by the reference
RMS <=.01 (reference RMS floor1e-8). These are fixed FP16/rotary reconstruction
tolerances, not quality gates. Check native hook normalization against the
model-order formula and de-rotated cache K with the same tolerances. Check
`old_content_K * d` against `float32(u) * float32(gamma)` with those bounds;
the equality is approximate because FP16 normalization and rotary rounding
have already occurred. Reject the experiment before fits if any parity gate
fails. Do not relax tolerances after observing results.

## Arms and controls

The baseline always uses the historical cached source content. The treatment
is defined operationally as `historical_K * d`, BEFORE overlap alignment.
This preserves the old cache direction exactly and tests only the addition of
the source RMS scalar. Hook `u * gamma` is a parity reference, not a separate
treatment. V is copied bit-for-bit from the same historical capture in all
arms; fresh rerun V is used only for the predeclared parity check.

Support the actual single nonempty semantic document region, with no wrapper
or added-point tokens. Reject unsupported geometry. Use the existing frozen
overlap mapping and primary+anchor blocks of2048 each, width4096 throughout.

- Baseline: historical post-keynorm/pre-RoPE K and V.
- Treatment: multiply historical K by the matched source d, then align.
- Rotated-RMS null: rotate d by one source token inside each document before
  multiplying historical K. Preserve its per-layer/head multiset exactly.
- FIT-mean RMS control: multiply each source head by its FIT-only mean d.
  First average over source tokens within each FIT article, then equally over
  FIT articles. Compute separate FIT32 and FIT+SELECTION64 means. Because this
  scalar is constant over token positions it can be applied after overlap;
  test this equivalence. No evaluation articles enter these means.

Per-coordinate FIT normalization cancels a positive constant mean-RMS
multiplier. Treat this arm as an equivalence sanity check, not independent
support for the mechanism. Require baseline and FIT-mean standardized FIT
and evaluation features to agree within maximum absolute error1e-4; report
scale-floor clipping counts and reject an equivalence failure without changing
the floor or tolerance. Gate4 below is redundant with this check and must not
be counted as another independent piece of evidence.

Retain the anchor-only and FIT-target-mean descriptive controls. Direct input
V equality is mandatory; target V predictions may differ because the full
predictor also uses source K. Do not mislabel target V prediction as an exact
negative control. Report source RMS ranges/quantiles, feature rank/conditioning,
parity maxima and parameter manifests. Hash new hook/RMS/parity evidence while
in memory. Preserve the small per-case RMS tensors and their file bindings on
the authorized server so the treatment is reproducible from the historical
cache. Do not save a second copy of the full source cache. Transfer only small
metadata, not captured tensors. Completion verifies these new small RMS files
once; historical tensor identities are stat-crosslinked without rehashing.

## Fitting and prospective decision

Reuse the unchanged accepted `probe_math.py` dual ridge implementation.
Each arm gets its own FIT-only feature normalization and target centering,
lambda=.01*mean(diag(K_FIT)), FP64 solves, TF32 off and deterministic cuBLAS.
The target content, common raw-target denominator and article-macro scoring
are identical across arms. First fit32/score SELECTION32, then refit64/score
OUTER64 once; no tuning or selective layer reporting. All32 target layers.

On BOTH splits require all of:

1. Treatment minus baseline mean key article-macro R² >=.02, key paired-article
   bootstrap95% lower bound >0, and strictly positive key gains on >=20/32 layers.
2. Value mean gain >=-.01 and paired-article95% lower bound >=-.01.
3. Treatment minus rotated-RMS null key mean gain >=.01 and paired-article95%
   lower bound >0.
4. Treatment minus FIT-mean RMS control key mean gain >=.01 and paired-article95%
   lower bound >0.

Use 10,000 bootstrap samples, seed2026100213, the same article resampling indices
across all arms, channels and layers. Report all raw document scores and gates.
Pass yields `SOURCE_RMS_METADATA_LINEAR_SIGNAL`; otherwise
`SOURCE_RMS_METADATA_LINEAR_SIGNAL_NOT_SUPPORTED`. No winner/promotion/quality/
qualification flag becomes true. Even a pass needs a separate frozen receiver
experiment on fresh data with the full source-zero/shuffle/untrained/native
controls, source-only proof and original quality gates. Those are not waived.

## Execution and closure

Authorized GH200 directory:
`/home/ubuntu/model-mesh-20260926/qwen-phi-source-rms-probe-v1/`.
Inspect local and remote jobs first; never duplicate a running process. Preserve
service25085 and the persistent exclusive lock device64769/inode19190451.
Use conservative source-model limits: minimum50GiB free,44GiB allocator,
48GiB own GPU process,64GiB hostRSS,900seconds child timeout. No local MPS.
Release the source model and hooks before the model-free ridge phase.

Freeze and hash code/config/evaluation-only payload; validate exact installed
files and actual remote CPU imports before one run. Require focused tests,
the real producer/math boundary and an independent readiness review. Preserve
failed evidence. After exit validate raw gates independently, strict-zero
cleanup, absent task PIDs, released original lock, unchanged historical input
stats and preserved service. Collect small metadata once. No repeated historical
content hashing, cache invalidation, service changes or target tensor transport.
