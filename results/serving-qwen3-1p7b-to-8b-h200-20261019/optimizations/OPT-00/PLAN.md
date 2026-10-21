# OPT-00 plan: phase benchmark and profiler harness

## Goal

Establish a trustworthy, request-correlated latency baseline for the exact Lily Qwen3 1.7B-to-8B inference path on one NVIDIA H200. This card changes observability and benchmark tooling only. It must not alter the mapper, model revisions, prompts, cache geometry, decoding semantics, or API response contract.

## Frozen identity

- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper: Lily canonical `G2n8-sup1k`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- Chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- Precision: BF16
- Hardware: one NVIDIA H200

A digest mismatch blocks GPU measurement.

## Bad metric and evidence gap

The current service exposes aggregate TTFT and decode measurements, but the mapped prefill/boundary aggregate does not attribute time to source prefill, mapper feature preparation, K/V GEMMs, target RoPE/cache materialization, target boundary, first-token selection, decode, text/SSE, and cleanup. Existing mapped-prefill numbers also are not joined request-by-request to the real HTTP/SSE benchmark. Therefore the repository cannot yet rank the dominant wall-time components or place same-process mapped and native-8B TTFT on the product quality-versus-TTFT plot.

## Smallest controlled change

1. Add opt-in request-scoped phase collection, CUDA event timing, memory snapshots, structured completion logging, and NVTX ranges to the existing service path.
2. Preserve instrumentation-off behavior and response payloads.
3. Extend the existing SSE benchmark to correlate response IDs with structured server logs.
4. Extend the canonical `kvt timing` command with an explicit same-device protocol so mapped and native-8B prefill use identical token IDs in one process.

No inference algorithm or numerical operation is intentionally changed.

## Hypotheses

- H1: instrumentation-off output and public API behavior are identical to the frozen path.
- H2: instrumentation-on phase totals reconcile with request wall time closely enough to rank the top three components. CPU-only phases may overlap asynchronous GPU work, so both event and wall boundaries must be retained and reconciliation documented.
- H3: instrumentation-off p50 differs from the prior path by less than 1% under an interleaved same-process comparison.
- H4: same-process native-8B versus mapped-path measurements show the actual TTFT advantage on identical prompts and reveal the crossover by prompt length.

## Immediate rejection conditions

- Different deterministic generated token IDs, finish reasons, usage, JSON body, or SSE ordering.
- Mapper/model/tokenizer/chat-template identity mismatch.
- Any instrumentation data included in the public response contract.
- Missing request correlation, negative timings, impossible phase order, or phase timing that cannot be reconciled with end-to-end measurement.
- Instrumentation-off p50 regression of 1% or more after interleaved warm measurement.
- Benchmark silently compares different tokens, model state, devices, or output limits.

## Required checks

### Local

- Import `kvt.serve` without Torch installed or initialized, as covered by the existing test contract.
- Collector disabled no-op behavior and context isolation.
- Structured log parsing with timestamp-prefixed lines and malformed lines.
- JSON and SSE contracts, response ID correlation, malformed requests, over-limit requests, and cancellation cleanup.
- Existing relevant unit and benchmark-harness tests.

### H200 real path

- Verify frozen identities through `/health`.
- Short JSON and SSE smoke plus long-context smoke through the actual server.
- Malformed JSON, missing messages, wrong model, excessive output limit, and cancellation/disconnect.
- Warm shape matrix: prompt tokens 32, 256, 1,024, 4,096, 8,192, 13,350 with one output token, plus 32, 1,024, and 13,350 with 128 output tokens.
- Same-process mapped and native-8B measurements on identical scored prompt IDs, with warmups and raw samples retained.
- Instrumentation-on versus instrumentation-off interleaved overhead measurement.
- Peak/allocated/reserved HBM around phase boundaries.

Nsight Systems and Nsight Compute are preferred, but the current pod does not have `nsys` or `ncu` installed. CUDA events, NVTX-ready code, PyTorch allocator statistics, and real-path benchmarks will be collected in this card. Missing Nsight kernel counters will be recorded as an external tooling limitation rather than inferred.

## Decision

OPT-00 is complete when the harness passes the public interface and correlation checks, produces raw mapped/native samples and phase summaries, identifies the largest phase for short TTFT, long TTFT, and 128-token decode, and documents measurement limitations. This observability-only card unlocks later cards but does not itself claim an inference speedup.
