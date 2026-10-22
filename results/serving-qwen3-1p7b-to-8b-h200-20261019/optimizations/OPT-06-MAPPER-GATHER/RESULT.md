# OPT-06 mapper gather elimination result

Status: **REJECTED_BY_H200_TIMING**  
Date: 2026-10-21 PDT, 2026-10-22 UTC  
Hardware: NVIDIA H200, SM90  
Runtime: PyTorch 2.8.0+cu128, CUDA 12.8, Triton 3.4.0

## Decision

Reject the indirect Triton gather-free GEMM and keep it only as a disposable default-off probe. It preserves the exact BF16 output and removes the large gather-related request allocations, but it is **29.96% to 37.89% slower** than the existing `index_select` plus cuBLAS `bmm` path at every tested length and for both key and value maps.

At 13,350 tokens, combined key plus value apply p50 increases from **48.500 ms to 63.303 ms**, a **30.52% regression** or about **14.80 ms** added directly to long-request mapper time. This is below the TTFT promotion threshold, so no runtime integration or service/token gate was attempted.

## Candidate exercised

The standalone probe in `raw/opt06_gather_free_mapper_probe.py`:

- loads the exact `G2n8-sup1k` artifact and validates semantic digest `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`;
- reuses the production BF16 packed weights, means, and ordered gather indices;
- reads the eight source blocks indirectly inside the GEMM instead of materializing the gathered activation;
- preserves the artifact's source order and eager BF16 centering/bias rounding points;
- writes directly to `[B, 36, 8, T, 128]`;
- is not imported by production and runs only with `--enable-candidate`.

## Numerical result

Expected before measurement: shape, dtype, layout, and BF16 operation semantics should match, but bitwise equality was not assumed because Triton and cuBLAS can use different reduction blocking.

Observed on the H200: **bitwise equality for every key and value element at all four lengths**.

| tokens | kind | bitwise equal | exact element fraction | max abs error | mean abs error | minimum layer cosine |
|---:|---|---|---:|---:|---:|---:|
| 1,024 | key | yes | 1.0 | 0 | 0 | 0.999999762 |
| 1,024 | value | yes | 1.0 | 0 | 0 | 0.999999881 |
| 8,192 | key | yes | 1.0 | 0 | 0 | 0.999999881 |
| 8,192 | value | yes | 1.0 | 0 | 0 | 0.999999940 |
| 13,350 | key | yes | 1.0 | 0 | 0 | 0.999999881 |
| 13,350 | value | yes | 1.0 | 0 | 0 | 0.999999881 |
| 32,768 | key | yes | 1.0 | 0 | 0 | 0.999999940 |
| 32,768 | value | yes | 1.0 | 0 | 0 | 0.999999881 |

The cosine values slightly below one are float32 cosine-reduction rounding. Direct BF16 comparison is bitwise equal and both absolute-error metrics are zero.

## H200 timing

Each row uses 10 warmups and 30 CUDA-event samples after Triton compilation/autotuning.

| tokens | kind | reference p50 | candidate p50 | candidate change |
|---:|---|---:|---:|---:|
| 1,024 | key | 1.836 ms | 2.520 ms | **+37.24%** |
| 1,024 | value | 1.829 ms | 2.523 ms | **+37.89%** |
| 8,192 | key | 14.940 ms | 19.416 ms | **+29.96%** |
| 8,192 | value | 14.856 ms | 19.399 ms | **+30.58%** |
| 13,350 | key | 24.276 ms | 31.657 ms | **+30.41%** |
| 13,350 | value | 24.224 ms | 31.646 ms | **+30.64%** |
| 32,768 | key | 59.661 ms | 78.019 ms | **+30.77%** |
| 32,768 | value | 59.414 ms | 77.643 ms | **+30.68%** |

The existing path remains faster despite materializing the gather because cuBLAS `bmm` uses Hopper much more efficiently than the synchronous indirect-load Triton kernel.

## HBM result

Peak request allocations exclude already-resident mapper weights and the source feature input. Values are per key or value apply.

| tokens | reference peak | candidate peak | saving |
|---:|---:|---:|---:|
| 1,024 | 720.00 MiB | 72.00 MiB | **648.00 MiB** |
| 8,192 | 2,396.25 MiB | 576.00 MiB | **1,820.25 MiB** |
| 13,350 | 2,758.92 MiB | 938.67 MiB | **1,820.25 MiB** |
| 32,768 | 4,124.25 MiB | 2,304.00 MiB | **1,820.25 MiB** |

The candidate uses zero activation-gather bytes and only 1,152 bytes of additional resident int32 gather indices. At 13,350 tokens, the existing path's full logical gathered activation traffic is 7.33 GiB per kind, while chunking limits one live gathered tensor to about 910 MiB. The measured 1,820.25 MiB peak saving indicates that the reference's non-contiguous batched-GEMM operand handling incurs another gather-sized live allocation in addition to the explicit gather.

## Compile blocker and limiting factor

The first H200 compilation attempted normal multi-stage Triton pipelining. Triton lowered the indirect BF16 activation load to `cp.async`, which cannot transfer a two-byte element, and compilation failed. Setting every candidate configuration to `num_stages=1` disabled async staging and made the full gate run.

That workaround is also the main performance blocker: the kernel loses Hopper's asynchronous global-to-shared pipeline and cannot match cuBLAS throughput. A future candidate would need a vectorized packed load, a CUTLASS/CuTe grouped formulation, or a band-aware prepack that restores TMA/`cp.async`-compatible movement without changing BF16 semantics. This probe does not justify that larger integration yet.

## Disposition and hygiene

- Production remains unchanged.
- The candidate is standalone and default-off.
- No qwen72b or preallocated-cache files were edited by this work.
- No commit was created.
- Raw evidence: `raw/h200-full.json` and `raw/h200-smoke.json`.
