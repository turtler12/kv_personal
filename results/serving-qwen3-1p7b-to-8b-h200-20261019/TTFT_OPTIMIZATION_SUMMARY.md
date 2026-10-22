# Qwen3 1.7B → 8B TTFT optimization summary

Date: 2026-10-21 PDT / 2026-10-22 UTC  
Production GPU: NVIDIA H200  
Model: exact Lily 1.7B → 8B system using `G2n8sup1k.safetensors`

## Current TTFT

| Measurement boundary | Sample | TTFT p50 | TTFT p95 | Notes |
|---|---:|---:|---:|---|
| Local production origin | 300 requests | **90.0 ms** | **128.3 ms** | Direct localhost OpenAI-compatible streaming endpoint, 34 prompt tokens, one output token |
| Public RunPod endpoint | 300 requests | **280.0 ms** | **663.8 ms** | Reused HTTPS connection, one output token |
| RunPod managed-proxy floor | 200 health + 200 malformed requests | **171–174 ms** | 197–256 ms | Immediate responses with no model inference |

The model/runtime is now substantially faster than the public number suggests. Roughly **170 ms of the public TTFT is imposed by RunPod's managed ingress before inference**. Further public TTFT improvement requires a lower-latency ingress path or exposing the authenticated origin through a different proxy.

## Optimization results

| ID | Optimization | Result | Decision | Key evidence |
|---|---|---|---|---|
| **OPT-00** | Request-correlated phase profiling and production baseline | Added phase timing with **0.32% profiling-off p50 overhead**. It improved observability, not TTFT. | **Promoted** | Public JSON/SSE, errors, concurrency, shape matrix, cancellation, and profiling-overhead checks passed. |
| **OPT-01** | Reuse per-token decode input and position buffers | Exact outputs passed, but 128-token decode wall improved only **1.07%**, below the 5% gate. | **Rejected** | Two 1,000-request soaks passed, but the speedup was too small. |
| **OPT-02** | StaticCache plus CUDA Graph decode buckets | Synthetic graph replay was fast, but real service requests produced different output text. | **Rejected** | Failed exact-output parity, so performance and production promotion were invalid. |
| **OPT-03** | Incremental ByteLevel text decoding and SSE optimization | Tokenizer microbenchmarks were much faster, but 128-token service wall p50 regressed **3.11%**. | **Rejected** | Public/API correctness passed, but end-to-end performance did not. |
| **OPT-04** | Decode-specialized attention, including FlashInfer/alternative SDPA paths | Attention was only **2.49%** of short target kernel time, and FlashInfer was slower for the important short case. | **Rejected by profile** | The maximum possible service gain was below the promotion threshold. |
| **OPT-05** | `torch.compile` source features and inverse-RoPE path | Key features exceeded numerical tolerance; value computation was slower and added up to **1.75 GiB**. | **Rejected** | Failed the feature-level numerical and memory gates before service integration. |
| **OPT-06** | Gather-free Triton mapper GEMM | Bitwise exact and saved up to **1,820 MiB** peak allocation, but ran **29.96–37.89% slower**. | **Rejected** | At 13,350 tokens, combined K+V mapping rose from 48.5 ms to 63.3 ms. |
| **OPT-07** | Defer DynamicCache construction until after the first emitted token | Short TTFT improved **3.78%** and long TTFT **1.86%**, but decode TTFT regressed about **18.3%**. | **Rejected** | Mixed result with a material multi-token regression. |
| **OPT-08** | Pass the exact boundary `DynamicCache` directly into serving | Short TTFT improved **5.94%**, long TTFT **1.77%**, and 128-token full wall **3.27%**, with exact outputs. | **Promoted** | Public API, cancellation, concurrency, exact-output, and 1,000-request zero-HBM-growth soak passed. |
| **OPT-09** | FlashAttention 3 source-prefill backend | Long TTFT improved **13.49%**, but 8 of 55 valid differential cases changed generated output. | **Rejected** | Large speedup, but semantic mismatch made it unsafe. |
| **OPT-10** | Adopt source model's first cache write without a copy | Exactness passed, but long end-to-end p50 regressed **0.33%** and short improved only **0.27%**. | **Rejected** | No meaningful end-to-end win. |
| **OPT-11** | `CUDA_DEVICE_MAX_CONNECTIONS=1` | Initial short result looked positive, but the 200-pair repeat regressed **0.82%** and worsened p95. | **Rejected** | Unstable and not repeatable. |
| **OPT-12** | Set OMP, MKL, OpenBLAS, and NumExpr thread pools to one thread | Two short runs improved **2.08–2.51%**; decode TTFT improved **3.37%**; long was neutral. | **Promoted** | All 640 paired outputs were exact and the live process environment was verified. |
| **OPT-13** | Bind the process to the GPU-local NUMA node | Canonical short TTFT regressed **5.16%** and the independent simple prompt regressed **3.42%**. | **Rejected** | Exact outputs, but consistently slower. |
| **OPT-14** | Persistent HTTP/1.1, chunked SSE, atomic chunks, and `TCP_NODELAY` | Correct persistent JSON/SSE transport. Local reused transport overhead fell to **1.64 ms**, but public TTFT did not improve. | **Partially promoted** | Origin transport changes were promoted. Nginx upstream keepalive was rolled back after public ABBA showed no win. |
| **OPT-15** | Measure and isolate the managed public-proxy floor | Immediate health and malformed responses took **171–174 ms p50** before any inference. | **External blocker identified** | Final public streaming TTFT was 280.0 ms p50. Alternate managed port 8000 was unavailable. |

## What is running in production

The production service currently includes:

1. **OPT-00** request-correlated instrumentation, disabled unless profiling is requested.
2. **OPT-08** exact boundary `DynamicCache` handoff.
3. **OPT-12** single-thread CPU library settings.
4. **OPT-14** persistent HTTP/1.1, chunked SSE, coalesced writes, and `TCP_NODELAY`.

The deployed `kvt/serve.py` and `kvt/arm.py` hashes exactly match the promoted branch files. The public endpoint passed authentication, JSON and SSE, malformed requests, limits, wrong-model and wrong-method handling, four-way concurrency, OpenAI Python SDK streaming/non-streaming, client-disconnect recovery, and follow-up requests. A 1,000-request mixed soak completed with zero errors and flat HBM at **24,428 MiB**.

## Bottom line

- **Best verified local TTFT:** **90.0 ms p50**.
- **Current public TTFT:** **280.0 ms p50**.
- **Successful model/runtime optimizations:** exact DynamicCache handoff and single-thread CPU tuning.
- **Successful serving optimization:** persistent HTTP/SSE with `TCP_NODELAY`.
- **Main remaining blocker:** RunPod's managed proxy adds approximately **171–174 ms p50**, so the next major public improvement should focus on ingress rather than kernels.

For detailed requirement-to-check traceability and raw evidence, see [`VERIFICATION_MATRIX.md`](VERIFICATION_MATRIX.md) and the individual folders under [`optimizations/`](optimizations/).
