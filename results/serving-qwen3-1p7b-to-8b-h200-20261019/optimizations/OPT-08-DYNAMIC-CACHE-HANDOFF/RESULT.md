# OPT-08 Result: ACCEPTED

The exact target-boundary `DynamicCache` is now handed directly to the serving decode loop. This removes the legacy-tuple roundtrip from the TTFT path while preserving the established detached legacy API for research callers.

## H200 matched performance

| Workload | Pairs | Baseline p50 | Candidate p50 | Change | Exact output |
|---|---:|---:|---:|---:|---|
| Chat, 34 prompt tokens, 1 output | 100 | 104.574 ms | 98.364 ms | **5.94% faster** | Yes |
| Long prefix, 13,351 prompt tokens, 1 output | 30 | 340.773 ms | 334.736 ms | **1.77% faster** | Yes |
| Fixed decode, 47 prompt tokens, 128 outputs | 10 | 104.763 ms TTFT | 75.995 ms TTFT | **27.46% faster** | Yes |

For the 128-token workload, full request wall p50 improved from 3290.283 ms to 3182.756 ms, a **3.27%** improvement. All paired response and reasoning hashes matched.

## API and stability acceptance

- Health: 200
- Non-streaming completion: 200
- Streaming completion and `[DONE]`: 200 and present
- Malformed JSON, missing messages, over-limit request, wrong model: 400
- Wrong method: 404
- Four concurrent requests: all 200
- Forced client disconnect followed by recovery request: recovery 200
- 1,000-request cache-busted soak: 1,000 successes, 0 errors, one exact-output hash group
- Candidate HBM before/after soak: 30,180 MiB / 30,180 MiB, delta 0 MiB
- Post-soak health: ready, idle, 0 failed requests
- Promoted production process: commit `f236b747`, source `/opt/kv_cache-opt08-f236b747`
- Post-promotion local API matrix: passed, including four concurrent requests and disconnect recovery
- Post-promotion authenticated public API: health 200, unauthenticated and invalid keys 401, valid JSON/SSE 200, expected invalid requests 400/404
- Post-promotion public persistent-connection TTFT: 267.162 ms p50, 274.808 ms p95; fresh-connection p50 307.113 ms

## Local validation

`42 passed` across:

- `tests/kvt/test_serve.py`
- `tests/kvt/test_serving_metrics.py`
- `tests/test_benchmark_provider_streaming.py`
- `research/kv-transfer/tests/test_benchmark_openai_sse.py`

The serving-specific identity and cancellation tests also prove that the exact returned cache object is reused, the legacy result remains available, and request cleanup still releases the lock.

## Decision

**ACCEPTED for production.** The short-chat gate cleared the preregistered 5% p50 requirement, longer and multi-token workloads did not regress, exact output was preserved, and API plus memory-soak gates passed.

## Raw evidence

- `raw/dynamic-handoff-paired-chat-100.json`
- `raw/dynamic-handoff-paired-long-30.json`
- `raw/dynamic-handoff-paired-decode128-10.json`
- `raw/dynamic-handoff-api-acceptance.json`
- `raw/dynamic-handoff-soak-1000.json`
- `raw/dynamic-handoff-soak-memory.json`
- `raw/dynamic-handoff-post-soak-health.json`
- `raw/opt08-production-local-acceptance.json`
- `raw/opt08-public-keepalive.json`
