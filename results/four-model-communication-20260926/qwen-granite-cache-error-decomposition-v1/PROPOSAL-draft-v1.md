# Qwen3 → Granite local cache-error decomposition

Status: **conditional prospective draft only**. Proceed only if the independently accepted direct-map evaluation misses either descriptive absolute reference—mean mapped-native KL or native-relative NLL delta at most `0.02`—in either fixed prefix bucket. This file authorizes no implementation, tensor read, remote action, or GPU run. It makes no fresh quality, route, winner, or promotion claim; all five qualification flags remain false.

## Question and fixed evidence

The completed layer-correspondence diagnostic used exposed TRAIN articles and ridge fits across all source–target layer pairs. Its selected map improved outer-split mean key R² from `0.166364` to `0.219195` and value R² from `-0.132577` to `-0.072384`, but absolute value prediction remained negative. That study measured linear representation predictability while choosing a map; it did not measure the errors produced by the two accepted trained endpoints.

The closed Qwen→Granite cache-supervision contrast changed training loss by adding `0.02 * normalized_prefix_cache_MSE` and failed its fixed relative gates in both buckets. The closed rank-64 capacity contrast added an active independently encoded branch and produced near-zero KL change. This proposal changes neither loss nor architecture. It asks where the accepted endpoints' realized prefix-cache error remains, before choosing a cold-start remap or a learned multilayer source combination.

## Single diagnostic

Reuse exactly the exposed E64 cases, their fixed order and two 32-case prefix buckets, accepted Qwen source tensors, frozen Granite native references, and the independently accepted cumulative-step-3,456 endpoints `pure_kl_control_endpoint_03456` and `direct_map_endpoint_03456`. Evaluate control first and direct map second. There is no training, optimizer, gradient, data selection, endpoint choice, coefficient, map, layer, seed, or threshold sweep.

For each case `c`, endpoint `a`, Granite target layer `l`, and component `q ∈ {key,value}`, compare the mapped and native **pre-RoPE content** matrices `M[c,a,l,q]` and `N[c,l,q]`, each shaped `[prefix_tokens, 1024]`. Split the established `[layers,tokens,2048]` content representation at width 1,024. Let `mean(N)[d]` be the arithmetic mean of native coordinate `d` across that case's prefix tokens. Record only finite scalar metadata:

`SSE[c,a,l,q] = Σ(t,d) (M[t,d] - N[t,d])²`

`SST[c,l,q] = Σ(t,d) (N[t,d] - mean(N)[d])²`

`normalized_error[c,a,l,q] = SSE / SST`

Center only the native denominator, independently per case, layer, component, and coordinate; do not center the residual numerator. Accumulate in FP64 in fixed token-major, coordinate-major order. A nonfinite value, geometry mismatch, or `SST <= 0` stops the diagnostic; no epsilon, clipping, replacement, or omitted layer is allowed.

Persist per-case scalar `SSE`, `SST`, and normalized error, plus endpoint identity and case/bucket identity. For every fixed bucket, layer, and component report: each endpoint's arithmetic mean normalized error; the arithmetic mean of paired `direct - control` normalized-error deltas; strict paired improvement count; and pooled `ΣSSE / ΣSST`. Report all 40 layers and both components without ranking, selection, significance threshold, or aggregate winner. These are descriptive mechanism data only.

## Execution and preservation

Reuse the accepted E execution boundary: source-only transfer, cached-suffix-only Granite execution, physical pre-adapter source-zero, native-full/native-cached parity, frozen models and adapters, exact case order, deterministic controls, and strict-zero cleanup. Target native content may be computed only for the diagnostic comparison and must never enter the mapped transferred path. Persist no cache, hidden state, logits, source tensor, native reference, or other tensor output.

Historical source tensors, native references, and checkpoints remain same-file-descriptor stat/manifest inputs: zero copy, transport, or content rehash. Revalidate identities before and after each load. Emit metadata only and perform zero tensor-file hashes because this diagnostic creates no tensor file.

The just-completed E run provides the resource projection: 279.284 seconds wall time for the full paired evaluation, 199 resource stages, peak allocated/reserved CUDA bytes `34,589,432,832`/`35,525,754,880`, maximum process GPU bytes `36,236,689,408`, and maximum RSS `4,291,887,104`. The proposed scalar reductions retain the same live mapped/native content and add only bounded FP64 accumulators. Keep the accepted outer/inner `600/480` seconds, 44 GiB allocator, 43 GiB process-GPU, 64 GiB RSS, 30 GiB disk reserve, lock, owner, TF32-disabled, and deterministic gates. Before payload freeze, a reviewed CPU-only shape arithmetic check must prove accumulator and metadata bounds from E64 token counts; failure stops rather than enlarging runtime or memory limits.

Stop after one independently accepted decomposition. A localized error pattern may motivate one separately proposed fixed intervention; it does not itself authorize cold-start training, a layer mixture, a cache-loss retry, or reuse of E64 for a fresh quality claim.
