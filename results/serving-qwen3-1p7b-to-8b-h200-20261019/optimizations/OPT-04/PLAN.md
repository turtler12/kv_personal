# OPT-04 plan: decode-specialized attention backend

Status: `REJECTED_BY_PROFILE`
Date: 2026-10-21
Final evidence: `RESULT.md`
Branch: `optimization/qwen3-1p7b-to-8b`
Production baseline: OPT-00 eager runtime with the exact Lily mapper

## Goal

Determine whether a decode-specialized attention backend can reduce real Qwen3-8B one-token decode latency without changing the exact Lily 1.7B-to-8B mapping, cache semantics, deterministic generated tokens, public API behavior, cancellation, or long-context behavior.

## Frozen identity

- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- Chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- Precision: BF16
- Hardware: one NVIDIA H200, compute capability 9.0
- Runtime: PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.3
- Target geometry: 36 layers, hidden size 4096, 32 query heads, 8 KV heads, head dimension 128, GQA ratio 4
- Context limit: 32,768 service tokens

A frozen-identity mismatch blocks promotion data.

## Baseline profiling already observed

The current target path uses Transformers SDPA with native GQA and a `DynamicCache`. For one-token decode, PyTorch already dispatches SDPA to its FlashAttention kernel.

An exact-shape H200 SDPA microprofile measured the current automatic backend at approximately:

- 32 cached tokens: 0.0333 ms per attention call
- 256 cached tokens: 0.0546 ms
- 1,024 cached tokens: 0.0542 ms
- 4,096 cached tokens: 0.0540 ms
- 13,350 cached tokens: 0.0593 ms
- 32,768 cached tokens: 0.0789 ms

Forcing the PyTorch FlashAttention selector produced the same output and timing within noise. cuDNN and memory-efficient SDPA were unavailable for this one-token GQA shape, while the math backend was substantially slower.

A full 36-layer target-model profile measured roughly 34 to 37 ms per one-token forward. Explicit FlashAttention kernels represented approximately:

- 2.49% of profiled kernel time at 32 cached tokens
- 4.55% at 1,024 cached tokens
- 9.59% at 13,350 cached tokens

DynamicCache concatenation and copies represented approximately:

- 10.00% at 32 cached tokens
- 12.06% at 1,024 cached tokens
- 28.22% at 13,350 cached tokens

These category shares are diagnostic rather than exhaustive because generated GEMM kernels were not fully classified. They are sufficient to show that replacing only the short-context attention kernel cannot deliver the required 5% real-service win even if its cost fell to zero. A contiguous-cache FlashInfer probe remains justified only to quantify compatibility and the upper bound. A paged-cache redesign is explicitly outside this narrow card because it changes cache ownership and repeats the semantic risk exposed by OPT-02.

## Hypothesis

A decode-specialized contiguous HND attention kernel may outperform the existing PyTorch FlashAttention dispatch at longer cache lengths while reading the same already-updated `DynamicCache` tensors. It is unlikely to meet the 5% short-context service threshold unless the backend also removes material framework or cache overhead.

## Smallest controlled experiment

1. Install a compatible FlashInfer build only into a disposable isolated target directory. Do not modify the production runtime environment.
2. Compare `single_decode_with_kv_cache` against the current PyTorch SDPA call using the exact Qwen3 geometry:
   - query shape `[32, 128]`
   - key/value HND shape `[8, T, 128]`
   - BF16
   - `kv_layout="HND"`
   - `pos_encoding_mode="NONE"` because Qwen3 applies RoPE before cache update
   - scale `1 / sqrt(128)`
3. Measure lengths 32, 256, 1,024, 4,096, 13,350, and 32,768 with warmups and CUDA events.
4. Compare both available tensor-core modes when supported.
5. Record import/JIT/setup cost separately from steady-state kernel time.
6. Do not edit serving code unless the isolated probe supports a plausible 5% service win and passes the numerical gate below.

## Preregistered numerical gate

For every tested cache length and backend mode:

- all output values must be finite
- maximum absolute attention-output error versus baseline SDPA must be at most `0.015625`
- mean absolute error must be at most `0.001`
- cosine similarity must be at least `0.9999`

Before any promotion, the candidate must also produce identical first greedy token IDs after the unchanged output projection for at least 100 deterministic real Qwen3 boundary states spanning short, medium, and 13.35k-token prompts. Full generated token sequences must be identical on the service golden suite. Numerical tolerance alone never overrides a token mismatch.

## Immediate rejection conditions

Mark `REJECTED_BY_PROFILE` without serving integration if any of the following holds:

- the isolated package cannot load on the frozen CUDA 12.8 and PyTorch 2.8 runtime without upgrading or replacing production dependencies
- the numerical gate fails
- top-1 differs for any first-logit boundary probe
- the candidate is not at least 20% faster than baseline attention at both 1,024 and 13,350 cached tokens
- the measured full-model attention share and candidate speedup imply less than a 5% possible 128-token decode-wall improvement
- the backend requires paged-cache ownership, cache conversion, cache duplication, or a model-wide forward retry

The 20% microkernel threshold is intentionally stronger than noise but does not itself justify promotion. The service gate remains authoritative.

## Candidate implementation, only if the probe passes

- Add a default-off target-decode attention adapter behind an explicit flag.
- Activate it only during repeated one-token target decode. Source prefill, mapping, target boundary, and all nondecode forwards remain baseline.
- Consume the already-updated contiguous DynamicCache K/V tensors directly in HND layout.
- Keep current SDPA as the same-call fallback. Never retry the whole model forward after cache update because that would append the current token twice.
- Permanently disable the candidate for a request after an import, shape, dtype, device, kernel, or invariant failure.
- Preserve exact cancellation, stop-token, streaming, metrics, and cleanup behavior.
- Record backend selection and fallback counts in health or request-correlated diagnostics without exposing secrets.

## Required local checks if implemented

- Torch-free `kvt.serve` import remains intact.
- Attention adapter shape, dtype, scale, device, and fallback tests pass.
- Baseline path is byte-for-byte unchanged while the flag is disabled.
- Exact fake-model output and cache-update traces pass.
- Existing serve, metrics, SSE, and provider-streaming tests pass.
- Python compilation, lint, and `git diff --check` pass.

## Required H200 checks if implemented

1. Stage the exact candidate in an isolated service while production stays on OPT-00.
2. Verify frozen identity through health.
3. Run at least 100 real boundary-state first-logit comparisons and require identical greedy IDs.
4. Compare deterministic nonstream and SSE outputs for output caps 1, 8, and 128, including ordered event digest, final text, finish reason, usage, model, and fingerprint.
5. Exercise public missing/bad/valid auth, malformed JSON, missing messages, wrong model, over-limit output, wrong method, four concurrent requests, forced disconnect, and post-cancellation recovery.
6. Run cache-busted, warm, same-H200 ABBA rotations with profiling disabled for the primary latency decision.
7. Primary workload: fixed decode, output cap 128, concurrency 1, at least 30 measured requests per arm per rotation.
8. Long-context workload: approximately 13,350 prompt tokens, matched output cap and token trace where practical.
9. Diagnostic phase profiling may run separately, but profiling data cannot replace client-observed wall time.
10. Run a 1,000-request soak and require no monotonic allocated/reserved HBM growth, no failed requests, and a healthy idle service afterward.

## Decision rule

- **PROMOTE** only if every exactness and API gate passes, 128-token p50 decode wall is at least 5% lower with repeated ABBA evidence, p95 TTFT does not regress by more than 5%, and the 13.35k prompt workload does not regress.
- **REJECTED_BY_PROFILE** if the isolated backend is incompatible, numerically unsafe, already redundant with the current kernel, or cannot plausibly reach the real-service threshold.
- **REJECTED_BELOW_THRESHOLD** if exactness passes but the integrated real-service gain is below threshold.
- **REJECTED_SEMANTIC_MISMATCH** on any token, text, event, usage, cache, API, cancellation, or cleanup mismatch.

All raw probes, environment facts, scripts, comparison code, and the final decision must be committed under this directory.
