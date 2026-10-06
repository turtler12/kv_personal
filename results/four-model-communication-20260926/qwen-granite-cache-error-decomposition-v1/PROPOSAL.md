# Qwen3 → Granite local cache-error decomposition

Status: **unapproved prospective draft only**. This file authorizes no implementation, tensor read, remote action, or GPU run. It makes no fresh quality, route, winner, or promotion claim; all five qualification flags remain false.

## Trigger and evidence boundary

The independently accepted direct-map evaluation missed both descriptive absolute references in both fixed buckets. Mean mapped-native KL changed from `0.585498` to `6.000822` for approximately-256 prefixes and from `0.703093` to `6.104846` for approximately-512 prefixes. The direct arm's mean KL over its last 64 TRAIN updates was `6.111891`. Read-only training/evaluation semantics inspection `abe8ff2f...` found no forward-map mismatch in the frozen code paths and observed the degradation during both training and held-out evaluation. This excludes the suspected forward-closure mismatch in those inspected paths; it does not establish a global map failure or explain the mechanism.

The completed layer-correspondence diagnostic used exposed TRAIN articles and ridge fits. Its selected map improved outer-split mean key R² from `0.166364` to `0.219195` and value R² from `-0.132577` to `-0.072384`, while absolute value prediction remained negative. That study measured linear representation predictability while selecting a map. The closed cache-supervision study changed training loss and was negative; the closed rank-64 capacity study changed architecture and produced near-zero KL change. This proposal changes neither training nor architecture. It measures the realized local cache errors of the accepted endpoints.

## Single fixed diagnostic

Reuse exactly the exposed E64 cases, their order and two 32-case prefix buckets, accepted source tensors, and accepted cumulative-step-3,456 endpoints. The frozen E native-reference files contain **logits, not prefix K/V**, and cannot supply the native cache content used below.

Use an endpoint-sequential outer loop: all 64 cases for `pure_kl_control_endpoint_03456`, then all 64 for `direct_map_endpoint_03456`. Keep only one case live. For each endpoint/case:

1. Run one isolated native Granite prefill on that case's exact accepted prefix IDs, in their exact order and prefix slice. Define `N` as FP32 pre-RoPE content returned by `cache_to_content` from this new native-prefix cache.
2. Map the accepted Qwen source through the frozen endpoint. Define `M` as the FP32 adapter-predicted pre-RoPE content immediately before `content_to_cache`.
3. Run the native-prefix-cache plus native suffix integrity path and compare its scored logits with the stat-loaded historical frozen native-full logits under the accepted parity tolerances.
4. Run mapped-correct-source cached suffix and physical-source-zero cached suffix for trace and integrity evidence. Neither mapped nor zero may execute a target-prefix forward or receive native target content.
5. Release native and mapped K/V and content promptly before the next case; record strict-zero cleanup at the accepted lifecycle boundary.

Wrong-source and map-matched seeded controls remain inherited accepted-E evidence. Do not rerun them or compute a new KL/NLL efficacy comparison. Persist only trace, provenance, parity, cache-error, resource, and cleanup metadata.

For case `c`, endpoint `a`, Granite layer `l`, and component `q ∈ {key,value}`, split each `[40,prefix_tokens,2048]` content tensor at width 1,024 into matrices `[prefix_tokens,1024]`. Let `mean(N)[d]` be the arithmetic mean of native coordinate `d` across prefix tokens. Accumulate in FP64, fixed token-major then coordinate-major order:

`SSE[c,a,l,q] = Σ(t,d) (M[t,d] - N[t,d])²`

`SST[c,a,l,q] = Σ(t,d) (N[t,d] - mean(N)[d])²`

`normalized_error[c,a,l,q] = SSE / SST`

Center only the native denominator, independently per endpoint execution, case, layer, component, and coordinate; do not center the residual numerator. A nonfinite value, geometry mismatch, or `SST <= 0` stops the diagnostic. No epsilon, clipping, replacement, or omitted layer is allowed.

Persist per-case scalar `SSE`, `SST`, and normalized error. For every fixed bucket, layer, and component report each endpoint's arithmetic mean normalized error, arithmetic mean paired `direct - control` delta, strict paired improvement count, and pooled `ΣSSE / ΣSST`. Report all 40 layers and both components without ranking, threshold, significance test, or winner. The endpoints differ in both trained weights and layer map; no observed delta may be causally assigned to the map.

## Preservation and bounds

Historical source tensors, frozen native-logit references, and checkpoints remain same-file-descriptor stat/manifest inputs: zero copy, transport, or content rehash. Revalidate identity before and after each load. Persist no cache, hidden state, logits, source tensor, native reference, or other tensor output; create and hash no tensor file.

The accepted E run took `279.284` seconds, with peak allocated/reserved CUDA bytes `34,589,432,832`/`35,525,754,880`, maximum process GPU bytes `36,236,689,408`, and maximum RSS `4,291,887,104`. Retain its outer/inner `600/480` seconds, 44 GiB allocator, 43 GiB process-GPU, 64 GiB RSS, 30 GiB disk reserve, lock, owner, deterministic, and TF32-disabled gates. Before payload freeze, a reviewed CPU-only shape projection must prove the one-case FP32 content, FP64 accumulator, and metadata bounds from E64 token counts; failure stops rather than enlarging a bound.

Stop after one independently accepted decomposition. It may motivate one separately proposed intervention, but authorizes no cold-start training, layer mixture, cache-loss retry, or fresh quality claim.
