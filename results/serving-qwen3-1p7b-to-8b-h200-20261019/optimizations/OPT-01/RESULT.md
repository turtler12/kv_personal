# OPT-01 result: allocation-free decode step

Status: **REJECTED_BELOW_THRESHOLD**  
Candidate commit: `dcd00c21`  
Baseline service commit: `c274ca3c006b9326515efc022189ab72f9a3a216`  
GPU: NVIDIA H200, `GPU-da807083-fc91-eeb8-aa64-e9ff935420b1`

## Decision

OPT-01 is rejected as a standalone production optimization. Request-local token and position buffer reuse was correct and repeatably faster, but the real-service client decode-wall p50 improved only **1.07%**, below the preregistered **5%** promotion threshold.

The code change was removed from the production branch and the H200 public service was returned to the verified OPT-00 baseline. The restored authenticated endpoint passed the full public acceptance matrix. The result remains useful as evidence and may be subsumed into a later CUDA Graph or static-cache card where stable addresses are required.

## Change tested

The candidate:

- computed the target device once per request
- allocated one `[1, 1]` token tensor and one `[1]` cache-position tensor only when a second token was needed
- constructed the `[1, 1]` position-ID view once
- updated token and position values in place before the unchanged eager model forward
- preserved the existing greedy `argmax`, stop checks, per-token SSE, dynamic-cache rebinding, cancellation, and cleanup

This did not make the full decode allocation-free. Transformers 4.57.3 `DynamicCache` still grows K/V storage per layer.

## Local and H200 validation

- Local focused suite: **48 passed in 6.39 s**.
- Exact H200 staged-source suite: **48 passed in 7.02 s**.
- Python compilation and `git diff --check` passed.
- `kvt.serve` remained Torch-lazy at import time.
- The focused buffer test verified exactly two tensor allocations, stable object identity, shared position storage, and the expected token/position update sequence.

## Isolated allocation microbenchmark

Seven H200 repetitions of 10,000 steps measured:

| Operation | Median per step |
|---|---:|
| Fresh token, position, and position-ID objects | 0.03110 ms |
| Reused buffers with in-place fills | 0.00860 ms |
| Isolated speedup | 3.62x |

The estimated absolute saving over 127 continued decode steps was only **2.86 ms**, already suggesting the card would be below the end-to-end threshold.

## Real-service fixed-decode comparison

The decision protocol ran the baseline and candidate as two real `kvt.serve` processes on the same H200, one request at a time. It used five warmup pairs and 30 measured pairs, alternated request order, used identical fixed-decode prompts and 128-token caps, and kept profiling disabled. The sampled SM clock remained 1,980 MHz throughout this protocol.

| Metric | Baseline | Candidate | Improvement |
|---|---:|---:|---:|
| Client decode wall p50 | 3,106.63 ms | 3,073.29 ms | **1.07%** |
| Full request wall p50 | 3,210.72 ms | 3,176.04 ms | **1.08%** |
| Paired median decode saving |  | 38.20 ms |  |
| Paired mean decode saving |  | 37.24 ms |  |

The paired bootstrap 95% interval for decode improvement was **0.78% to 1.34%**. It does not straddle zero, so the small win is real under this protocol, but it is far below the 5% promotion threshold.

Separate-process ABBA rotations were retained in `raw/abba/` but excluded from the decision because the GPU entered distinct approximately 67-token/s and 41-token/s performance modes. The dual-service alternating protocol removed that process-order confound.

## Correctness and API evidence

- All 30 baseline and 30 candidate fixed-decode requests had the same response hash, reasoning hash, 131 SSE chunks, and usage.
- Three non-stream golden cases at output caps 1, 8, and 128 matched exactly in text, hash, finish reason, usage, model, and system fingerprint.
- Short and long-prefix paired one-token responses had identical hashes and chunk counts.
- A forced TCP reset after the first generated SSE token incremented `cancelled_requests` by one, returned the runtime to `busy: false`, and a follow-up request returned HTTP 200.
- Authenticated public acceptance passed health, valid JSON, valid SSE, four concurrent requests, malformed JSON, missing messages, wrong model, excessive output limit, wrong method, missing authentication, and bad authentication.

## TTFT regression gates

Because decode buffers are allocated only after the first selected token and only when another forward is needed, one-token TTFT should remain unchanged. The paired real-service measurements confirmed this:

| Profile | Baseline p95 | Candidate p95 | Regression |
|---|---:|---:|---:|
| Short chat | 103.86 ms | 104.21 ms | +0.34% |
| Long prefix | 349.15 ms | 345.22 ms | -1.13% |

Both passed the no-more-than-5% p95 regression gate.

## Allocation soak

A first 1,000-request block with output cap 2 completed 1,000 of 1,000 requests successfully after 20 warmups, with zero failures and a 20 MiB process-HBM increase from allocator warmup. A second 1,000-request block completed 1,000 of 1,000 requests successfully and remained exactly flat at **23,184 MiB before and after**.

The final candidate health state was `ready`, `busy: false`, with zero failed requests.

## Final production state

- The rejected candidate is no longer serving production traffic.
- Port 8000 is owned by the verified OPT-00 launcher with profiling disabled and the fused mapper enabled.
- The public bearer-auth endpoint passed health, JSON, SSE, malformed-request, authentication, four-way concurrency, and 64-token decode checks after the rollback.

## Why the card was rejected

Target model forward kernels dominate decode. Removing service-loop construction of two tiny tensors saves tens of microseconds per token, but the 8B forward costs tens of milliseconds per token. The measured improvement is useful but not large enough to carry standalone production complexity.

## Next card

Proceed to **OPT-02 decision work**, not automatic implementation. First determine whether CUDA Graph capture is feasible with the current Transformers `DynamicCache`, whose per-layer K/V growth changes storage addresses. If stable cache addresses require a bounded static cache, preregister that as part of OPT-02 and retain an explicit eager fallback. The rejected OPT-01 buffer reuse can be reintroduced inside that feature because stable token and position addresses are a graph prerequisite.
