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

## Conclusion

The result is mixed and within run-to-run noise. Tensor reuse did not produce a material or consistent speedup, so it was not promoted to production. The dominant cost remains the target-model forward pass and the required per-token device-to-host synchronization. Larger gains require a different decode architecture, most likely speculative decoding, a graph-capturable decode path with changed streaming synchronization, or continuous batching.
