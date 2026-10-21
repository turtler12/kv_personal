# OPT-01 plan: allocation-free decode step

## Goal

Remove avoidable per-token tensor allocation and Python object churn from the exact Lily Qwen3 1.7B-to-8B target decode loop without changing token selection, cache semantics, cancellation, streaming, model revisions, mapper identity, precision, or the public API.

## Frozen identity

- Baseline service commit: `c274ca3c006b9326515efc022189ab72f9a3a216`
- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- Chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- Precision: BF16
- Hardware: one NVIDIA H200

A frozen-identity mismatch blocks GPU measurement.

## Bad metric and evidence

The OPT-00 profiled 128-token request measured:

- client wall p50: `3316.90 ms`
- decode-total CUDA p50: `3249.75 ms`
- target decode-forward CUDA p50: `2984.28 ms`
- text/SSE CUDA-correlated p50: `79.13 ms`

`KVTChatRuntime.generate` currently constructs a fresh CUDA token tensor, a fresh CUDA position tensor, and a new `position_ids` view for every target decode step after the first token. Those operations occur outside the `decode_forward` range and are repeated up to 127 times in the canonical fixed-decode request.

## Hypothesis

Preallocating one-token input, cache-position, and position-ID buffers once per request and updating the scalar values in place will reduce 128-token decode wall time by at least 5% while preserving exact tokens and SSE deltas.

The hypothesis is intentionally narrow. It does not claim that the model forward kernels become faster. If the measured improvement is below 5%, this card will be rejected as below threshold and its evidence retained before moving to CUDA Graph or backend work.

## Smallest controlled change

1. Add a private, Torch-lazy decode-step buffer helper in `kvt/serve.py`.
2. Allocate a `[1, 1]` long token buffer and a `[1]` long position buffer on the target device once after the target boundary is ready.
3. Construct the `[1, 1]` position-ID view once.
4. Before each decode forward, update the token and position buffers in place and pass the stable tensors to the existing target-model call.
5. Compute the target model device once for the request.
6. Preserve the existing greedy `argmax`, stop-token handling, cancellation checks, per-token decoder calls, SSE emission, dynamic-cache updates, instrumentation ranges, and eager execution.

No CUDA Graph, attention backend, mapper, model, cache representation, quantization, token-selection, or API changes belong in this card.

## Immediate rejection conditions

- Any generated token, finish reason, usage, final text, or concatenated SSE delta differs from baseline.
- Any cache position or position-ID differs from the baseline sequence.
- JSON, SSE, cancellation, malformed-request, authentication, or over-limit behavior regresses.
- Frozen service identity changes.
- H200 128-token decode wall-time p50 improves by less than 5% after matched warm baseline/candidate rotations, unless profiler evidence clearly shows that allocation cost is below the decision threshold. In that case record `REJECTED_BELOW_THRESHOLD`.
- p95 TTFT regresses by more than 5%.
- Allocated or reserved HBM grows across the soak after warmup.

## Required local checks

- `kvt.serve` still imports without Torch at module import time.
- The helper allocates the required buffers once and reuses tensor identity across decode steps.
- Token and position values and shapes match the original path for multiple decode steps.
- Existing serve, metrics, and SSE benchmark tests pass.
- Python compilation and `git diff --check` pass.

## Required H200 checks

1. Stage the exact candidate source and rerun the focused suite in the H200 runtime.
2. Verify `/health` identity and steady-state service readiness.
3. Replay deterministic JSON and SSE golden requests against baseline and candidate, retaining token/text/finish/usage and event-order evidence.
4. Exercise malformed JSON, missing messages, wrong model, over-limit output, authentication failures, four concurrent requests, and forced disconnect cleanup.
5. Run warm, cache-busted fixed-decode 128-token measurements using at least two baseline/candidate rotations with identical prompts, warmups, repetitions, output cap, and process lifecycle.
6. Run short and 13.35k one-token TTFT checks to enforce the p95 regression gate.
7. Run a 1,000-request short soak or the largest practical equivalent, recording completed/failed/cancelled requests and CUDA allocated/reserved memory before and after warm steady state.

## Decision rule

- **KEEP** only if correctness gates pass and 128-token decode wall p50 improves by at least 5% with no more than 5% p95 TTFT regression and no allocator growth.
- **REJECTED_BELOW_THRESHOLD** if correctness passes but the real service improvement is under 5% or absent.
- **REJECTED_CORRECTNESS** on any semantic, API, position, cache, or cleanup mismatch.

All raw samples, environment identity, comparison code, and the keep/reject conclusion must be committed under this directory.
