# OPT-03 result: exact incremental text streaming

Status: `REJECTED_BELOW_THRESHOLD`
Date: 2026-10-21
Branch: `optimization/qwen3-1p7b-to-8b`
Candidate commit: `7fd68a14`
Rollback commit: `d1a05bef`
Production decision: do not promote

## Decision

Reject the guarded ByteLevel incremental `StreamDecoder` as a standalone production optimization.

The candidate preserved exact tokenizer deltas, final text, ordered SSE events, usage, finish reasons, cancellation, recovery, and public API behavior. It was dramatically faster in isolated tokenizer microbenchmarks. However, request-correlated real H200 measurements did not satisfy the preregistered production gates: `text_sse` CPU fell by only 24.06% at 512 output tokens and 34.75% at 1,024 output tokens, below the required 50%, while 128-token p50 wall time regressed by 3.11%, above the allowed 1%.

The result is useful evidence that full-prefix token decoding is inefficient but not a dominant enough standalone production bottleneck under the current per-token serving instrumentation and target-forward workload. The candidate was reverted. Production remains on the verified OPT-00 eager runtime with the exact Lily mapper.

## Frozen identity

The baseline and candidate used the same production identity:

- source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- mapper digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- dtype: BF16
- context limit: 32,768
- GPU: one NVIDIA H200

## Candidate

The candidate retained the existing `StreamDecoder` interface and guarded the new path behind the pinned fast-tokenizer ByteLevel decoder and cleanup settings. It:

- retained all generated IDs for exact fallback and final reference decoding
- skipped the pinned tokenizer's special IDs
- decoded only a bounded pending token-string suffix
- held one trailing replacement character consistently with the baseline behavior
- permanently fell back to full-prefix reference decoding after conversion or incremental decode failures
- left model execution, token selection, stop checks, mapper behavior, SSE schema, and cancellation ownership unchanged

The implementation changed only `kvt/serve.py` and focused serving tests. It did not alter the GPU model path.

## Correctness and API acceptance

All correctness gates passed:

- 56 focused tests passed locally before H200 staging.
- The same 56 focused tests passed in the pinned H200 runtime.
- The actual committed decoder class matched the pinned tokenizer reference in 1,406 differential cases with zero delta or final-text failures.
- Baseline and candidate real services produced identical content hashes, normalized ordered SSE event hashes, usage, and finish reasons for caps 1, 8, 128, 512, and 1,024, including multilingual text, emoji, code, and repeated numeric output.
- All nine profiled ABBA measurement pairs preserved exact JSON/SSE behavior.
- The candidate API matrix returned the expected statuses for health, valid JSON, valid SSE, malformed JSON, missing messages, over-limit output, wrong model, and wrong method.
- Four concurrent candidate requests all returned 200.
- A forced client disconnect after the first SSE event incremented `cancelled_requests` from 0 to 1, cleared `busy`, preserved `failed_requests=0`, and was followed by a successful recovery request.

## Performance evidence

### Isolated tokenizer work

The pinned tokenizer probes established that the algorithm itself removes quadratic full-prefix decode work:

| Output tokens | Reference p50 | Candidate p50 | Isolated speedup |
|---:|---:|---:|---:|
| 128 | 3.149 ms | 0.307 ms | 10.24x |
| 512 | 40.708 ms | 1.178 ms | 34.55x |
| 1,024 | 139.940 ms | 2.315 ms | 60.45x |

These measurements are useful feasibility evidence but are not a production acceptance result.

### Request-correlated H200 service path

The primary diagnostic run used two isolated real services on the same H200, phase profiling on, exact matched token traces, warmups, and alternating baseline/candidate order. Each reported p50 below contains three measured requests per arm.

| Workload | Baseline wall p50 | Candidate wall p50 | Wall change | Baseline `text_sse` CPU p50 | Candidate `text_sse` CPU p50 | CPU reduction |
|---|---:|---:|---:|---:|---:|---:|
| multilingual, 128 output | 3,650.18 ms | 3,763.80 ms | +3.11% | 87.514 ms | 80.424 ms | 8.10% |
| code, 512 output | 17,352.85 ms | 16,353.04 ms | -5.76% | 480.690 ms | 365.046 ms | 24.06% |
| count, 1,024 output | 33,503.33 ms | 29,251.14 ms | -12.69% | 1,027.606 ms | 670.489 ms | 34.75% |

The wall measurements were noisy because target decode remained dominant and varied between paired requests. The request-correlated `text_sse` measurement is the card's targeted metric. It improved, but did not reach the preregistered 50% reduction at either 512 or 1,024 tokens. The short-output regression guard also failed.

The optimization therefore does not qualify for production even though it is semantically exact.

## Rollback and production safety

- Reverted candidate commit `7fd68a14` in `d1a05bef`.
- Ran the focused baseline serving suite after rollback: 28 passed.
- Stopped the disposable candidate service on port 8001 and the disposable profiled baseline on port 8002.
- Kept the public production service on port 8000 running throughout candidate testing.
- Rechecked the public authenticated API after rollback:
  - health 200
  - missing and bad authorization 401
  - valid JSON and SSE 200
  - malformed JSON, missing messages, over-limit output, and wrong model 400
  - wrong method 404
  - four concurrent requests all 200
  - all prompt-shape probes and the 64-token decode probe 200

The API key and its value are not stored in this result directory.

## Evidence

- `PLAN.md`
- `raw/opt03_decoder_probe.py`
- `raw/opt03-decoder-probe.json`
- `raw/opt03_stream_microbench.py`
- `raw/opt03_stream_microbench.json`
- `raw/opt03_candidate_tokenizer_probe.py`
- `raw/opt03-candidate-tokenizer-probe.json`
- `raw/opt03_service_parity.py`
- `raw/opt03-service-parity.txt`
- `raw/opt03_profiled_abba.py`
- `raw/opt03-profiled-abba-client.txt`
- `raw/opt03_analyze_profiled_abba.py`
- `raw/opt03-profiled-abba-analysis.json`
- `raw/opt03-baseline-profiled.log.gz`
- `raw/opt03-candidate-profiled.log.gz`
- `raw/opt03_candidate_api_acceptance.py`
- `raw/opt03-candidate-api-acceptance.json`
- `raw/opt03-production-postrollback-acceptance.json`

## Routing

Do not reintroduce this change as a standalone production optimization. It may be reconsidered only as a small internal component of a later card that already delivers a validated end-to-end win, with the exact fallback and differential tests preserved.

Continue with:

1. `OPT-04` to profile and, only if supported exactly, test a decode-specialized attention backend against the dominant target-forward cost.
2. `OPT-09` for long-context source-prefill TTFT.
3. `OPT-05` for fused source-feature and inverse-RoPE mapping work after the larger decode and prefill opportunities are measured.
