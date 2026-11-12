# Qwen3-8B decode tensor reuse canary

Date: 2026-11-12
Candidate commit: `cf003dd37`
Decision: **Do not deploy**

## Change tested

The candidate preallocated and reused the per-token input, argmax output, cache-position, and position-id tensors in `KVTChatRuntime.generate`. It preserved the existing greedy token selection and host synchronization required for streaming, stop-token handling, and cancellation.

## Test setup

- Production and candidate ran simultaneously on separate NVIDIA H100 80GB GPUs on the same host.
- Production used the existing GPU1 container.
- Candidate used an isolated container on GPU0, bound only to localhost port 8108.
- Same image, model revisions, mapper, cache files, request profiles, output cap, and benchmark client.
- Streaming SSE, concurrency 1, cache-busted requests.
- Short profile: one warmup plus five measured requests.
- Long profile: one warmup plus three measured requests.
- Output cap: 160 tokens.

## Median results

| Profile | Runtime | TTFT | Wall time | Decode rate |
|---|---|---:|---:|---:|
| Short fixed decode | Production | 247.3 ms | 3351.2 ms | 51.56 tok/s |
| Short fixed decode | Candidate | 279.1 ms | 3432.1 ms | 50.54 tok/s |
| Long fixed decode | Production | 481.5 ms | 3669.7 ms | 49.87 tok/s |
| Long fixed decode | Candidate | 476.6 ms | 3605.4 ms | 50.82 tok/s |

Candidate deltas:

- Short: decode rate -1.99%, wall time +2.41%, TTFT +12.90%.
- Long: decode rate +1.90%, wall time -1.75%, TTFT -1.02%.

## Broader workflow and concurrency validation

The candidate also passed the following packaged-runtime integration paths:

- Blocking completion returned HTTP 200, exact text `four`, and correct usage counts.
- Streaming completion returned HTTP 200, multiple SSE chunks, exact text `four`, and `[DONE]`.
- Malformed JSON, wrong model ID, and an oversized completion request each returned the expected HTTP 400 error.
- A client disconnect during streaming incremented `cancelled_requests`, released the serialized GPU lock, and returned health to `busy: false` with no failed requests.
- The candidate started from the production image with only `kvt/serve.py` mounted as the changed artifact, using the same model, mapper, entrypoint, cache, and health workflow.

Concurrent benchmark medians:

| Workload | Runtime | Valid | Requests/s | TTFT | Wall time | Decode rate |
|---|---|---:|---:|---:|---:|---:|
| Short, concurrency 4 | Production | 8/8 | 0.533 | 3955.3 ms | 5752.1 ms | 51.83 tok/s |
| Short, concurrency 4 | Candidate | 8/8 | 0.535 | 4629.3 ms | 6430.8 ms | 53.80 tok/s |
| Long, concurrency 2 | Production | 2/2 | 0.442 | 1653.6 ms | 3468.4 ms | 52.35 tok/s |
| Long, concurrency 2 | Candidate | 2/2 | 0.442 | 1531.7 ms | 3469.1 ms | 49.04 tok/s |

The runtime serializes GPU work, so concurrency mainly adds queueing. The candidate did not improve achieved request throughput. It substantially worsened short concurrent TTFT and wall time, while long concurrent wall time was unchanged and decode rate was lower.

## Conclusion

The result is mixed and within run-to-run noise. Tensor reuse did not produce a material or consistent speedup, so it was not promoted to production. The dominant cost remains the target-model forward pass and the required per-token device-to-host synchronization. Larger gains require a different decode architecture, most likely speculative decoding, a graph-capturable decode path with changed streaming synchronization, or continuous batching.
