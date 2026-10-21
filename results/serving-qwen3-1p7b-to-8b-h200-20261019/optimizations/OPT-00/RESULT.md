# OPT-00 result: phase benchmark and profiler harness

Status: **COMPLETE_OBSERVABILITY_ONLY**  
Service commit: `c274ca3c006b9326515efc022189ab72f9a3a216`  
Baseline service commit: `36d08aa0bd224d45c12f5efb3040ef9b8632e724`  
GPU: NVIDIA H200, `GPU-da807083-fc91-eeb8-aa64-e9ff935420b1`

## Decision

OPT-00 is complete. It adds opt-in, request-correlated CPU/CUDA phase timing, NVTX ranges, memory snapshots, structured completion logs, an SSE correlation harness, and a same-process colocated native-versus-mapped timing protocol. Instrumentation is disabled in the production service.

This card is observability-only. It does **not** claim an inference speedup.

## Frozen identities

| Item | Verified value |
|---|---|
| Source | `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Target | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` |
| Mapper | `/opt/kvt-artifacts/G2n8sup1k.safetensors` |
| Mapper semantic digest | `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a` |
| Tokenizer digest | `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931` |
| Chat-template digest | `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8` |
| Precision | BF16 |
| Maximum context | 32,768 tokens |

The service `/health` response verified all of these values after the final restart.

## Change made

- Added an opt-in request-scoped collector using `ContextVar` isolation.
- Added CPU wall boundaries, CUDA events bound to the request device, optional NVTX ranges, and allocator snapshots.
- Instrumented validation, rendering, queueing, source prefill, cache handoff, mapper subphases, target boundary, token selection, decode, text/SSE, and cleanup.
- Added one request-ID-correlated structured completion record after cleanup.
- Preserved the existing always-on `completion_timing` log.
- Extended the real OpenAI-compatible SSE benchmark with warmups, response-ID matching, bounded server-log polling, and raw phase aggregation.
- Added explicit same-device `colocated-v1` timing that alternates native 8B and mapped end-to-end measurements on identical scored prompts.
- Fixed benchmark correctness issues found during review: fused environment leakage, CUDA device binding, `cuda`/`cuda:0` identity, effective mapper cache keys, repeated-phase aggregation, and serve logging initialization.

## Correctness evidence

- Local focused suite: **47 passed**.
- H200 focused suite against the exact staged source: **47 passed in 6.82 s**.
- Python compilation and `git diff --check` passed.
- JSON and SSE response contracts passed.
- Public authentication, malformed JSON, missing messages, wrong model, excessive output limit, wrong method, four-way concurrency, and OpenAI SDK streaming/non-streaming paths passed.
- Final local shape matrix: **9 of 9** requests returned HTTP 200, including 4k, 8k, and 13.35k prompt soaks plus 128-token decode at short, 1k, and 13.35k prompts.
- Forced client disconnect incremented `cancelled_requests` by one. The service returned to `ready`, `busy: false`, with zero failed requests.
- Production steady-state HBM after validation was approximately **23,108 MiB**.

The exact Lily canonical quality evidence remains the existing full 24-cell reproduction at the published three-decimal precision. OPT-00 did not change numerical inference operations.

## Instrumentation-off overhead

The short-request comparison rotated old and new services twice. Each rotation used ten warmups and 100 measured cache-busted requests.

| Metric | Original service | OPT-00 code, profiling off | Delta |
|---|---:|---:|---:|
| Requests | 200 | 200 | 0 |
| TTFT p50 | 68.553 ms | 68.774 ms | **+0.322%** |
| TTFT mean | 77.133 ms | 76.884 ms | **-0.324%** |
| TTFT p95 | 105.472 ms | 106.223 ms | +0.712% |

The preregistered p50 acceptance threshold was less than 1% overhead. **Passed.**

## Request-correlated phase results

All measured client response IDs matched a server completion record: 30 of 30 short, 10 of 10 long-prefix, and 10 of 10 fixed-decode requests.

### Short TTFT, 34 prompt tokens to one output token

- Client TTFT p50: **81.58 ms**
- Target boundary CUDA p50: **33.26 ms**
- Source prefill CUDA p50: **30.93 ms**
- Total mapping CUDA p50: **6.61 ms**

The mapper is not the largest short-prompt bottleneck. Fixed target-boundary and source-prefill work dominate.

### Long TTFT, approximately 13.35k prompt tokens to one output token

- Client TTFT p50: **302.64 ms**
- Source prefill CUDA p50: **179.55 ms**
- Total mapping CUDA p50: **61.28 ms**
- Target boundary CUDA p50: **19.83 ms**

Source prefill is the largest long-context component. Mapping is second and remains large enough to justify dedicated kernel work.

### 128-token decode

- Client wall p50: **3,316.90 ms** with profiling enabled
- Decode total CUDA p50: **3,249.75 ms**
- Target decode forward CUDA p50: **2,984.28 ms**
- Text/SSE CUDA-correlated p50: **79.13 ms**

Target autoregressive decode overwhelmingly dominates long completions.

Nested CUDA ranges overlap and must not be summed. Request-level CPU totals reconciled with client wall medians within approximately 2.4 to 3.7 ms across the three profiles.

## Quality versus TTFT

Quality uses Lily's canonical full-suite scores. TTFT uses the same process, identical scored prompt IDs, one H200, BF16, the exact downloaded mapper, five warmups, and 30 alternating repetitions per prompt. Short suites use full-prompt transfer. Long suites use Lily's canonical context-only transfer split.

| Suite | Median tokens | Native 8B TTFT | Mapped TTFT | TTFT advantage | Speedup | Quality retention |
|---|---:|---:|---:|---:|---:|---:|
| PIQA | 10 | 24.82 ms | 47.39 ms | -90.9% | 0.52x | 97.2% |
| HellaSwag | 32 | 24.62 ms | 47.08 ms | -91.2% | 0.52x | 91.9% |
| ARC-Challenge | 35 | 24.97 ms | 47.45 ms | -90.1% | 0.53x | 83.3% |
| ContractNLI | 3,114 | 107.09 ms | 71.61 ms | **+33.1%** | **1.50x** | 102.5% |
| QuALITY | 6,972 | 256.46 ms | 148.88 ms | **+41.9%** | **1.72x** | 82.6% |
| BAMBOO PaperQA | 7,508 | 279.79 ms | 160.00 ms | **+42.8%** | **1.75x** | 95.9% |
| LongBench v2 | 10,805 | 423.67 ms | 234.32 ms | **+44.7%** | **1.81x** | 104.7% |
| LongHealth | 12,336 | 504.41 ms | 271.83 ms | **+46.1%** | **1.86x** | 82.8% |

The mapped path is slower on very short prompts because its fixed mapping and target-boundary costs exceed the source-prefill savings. It is already beneficial at the 3,114-token point and reaches 1.72x to 1.86x native-8B TTFT performance on the measured 6.8k to 12.3k long suites under Lily's context-only protocol.

Plot: [`quality-vs-ttft.svg`](quality-vs-ttft.svg)

## Production state

- Final service: profiling off, fused mapper on, one H200.
- Public bearer-auth proxy: active and revalidated after the final restart.
- The API secret is intentionally excluded from git and result artifacts.
- Health after final validation: `ready`, `busy: false`, 9 completed shape requests, 1 cancelled disconnect request, 0 failures.

## Failures and limitations

- The pod did not include Nsight Systems or Nsight Compute, so this card does not claim kernel-level occupancy, bandwidth, or tensor-core counters.
- FlashAttention, FlashInfer, and CUTLASS Python packages were not installed.
- The full Lily quality scores are robust full-suite values, but colocated timings use one or two exact scored prompts per suite. Short suites use full transfer and long suites use Lily's context-only split. Raw 30-repetition timing samples are retained in `raw/colocated_timing/cache/`.
- Local Python 3.13 aborted while importing optional NumPy/Torch native libraries in a broader test invocation. The focused local suite and the exact H200 runtime suite passed.
- The configured git remote did not complete non-interactively. Local commits and the deployed H200 source are intact, but the branch remains unpushed.

## Next card

Run **OPT-01 allocation-free decode step** next. Decode forward accounts for roughly 2.98 seconds of the 3.32-second 128-token request, making it the highest-impact exact-path target for ordinary generation.

After OPT-01:

1. Use OPT-02 only if the updated decode trace remains launch-bound.
2. For long-prompt TTFT, profile and test OPT-09 source-prefill backend work before assuming the mapper kernel is first priority.
3. Proceed to OPT-05 and OPT-06 for the measured 61 ms long-context mapping component.
4. Treat OPT-11 as a separate production-throughput project because the service is still globally GPU-serialized.
