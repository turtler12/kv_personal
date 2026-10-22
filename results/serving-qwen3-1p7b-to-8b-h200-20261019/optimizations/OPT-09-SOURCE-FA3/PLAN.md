# OPT-09 plan: thresholded FlashAttention-3 source prefill

Status: `REJECTED_SEMANTIC_MISMATCH`
Date: 2026-10-21 PDT, 2026-10-22 UTC
Branch: `optimization/qwen3-1p7b-to-8b`
Production baseline: OPT-08 exact DynamicCache handoff

## Goal

Test whether Hopper FlashAttention-3 can reduce long-context TTFT by accelerating only the Qwen3-1.7B source prefill while preserving the exact Lily mapper, target boundary, target decode, tokenizer, API contract, and generated outputs.

## Frozen identity

- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Precision: BF16
- Hardware: NVIDIA H200, compute capability 9.0
- Runtime: PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.3
- FA3 binary: `kernels-community/flash-attn3` snapshot `e29f138fc363b396e5d2706c8a5f6fa7d36f41e0`, exact torch 2.8/CUDA 12.8 build

## Candidate

Register a source-only Transformers attention backend. Dispatch to FA3 only when source query length is at least 8,192 tokens. Keep the existing PyTorch SDPA path below the threshold and keep the target model unchanged.

The experiment is default-off and isolated from production. It may change attention reduction order, so internal cache tensors need not be bitwise identical, but deterministic generated text, reasoning, usage, and SSE behavior must match the OPT-08 baseline on every acceptance case.

## Preregistered gates

1. Direct source-prefill performance must improve at 8,192 and 13,350 tokens.
2. Short source prefill must not be routed to FA3.
3. Exact generated output must match on paired long-prefix requests, multi-token requests, varied long prompts, and a 100-case differential.
4. Any generated-output mismatch is immediate `REJECTED_SEMANTIC_MISMATCH`.
5. Production integration, API acceptance, and soak testing happen only after the output differential passes.

## Final disposition

The candidate improved 13,350-token source-forward p50 from 179.807 ms to 148.455 ms and improved paired long-prefix service TTFT p50 by 13.49%. Near the 32k service limit it saved 82.9 to 167.0 ms in the three measured cases.

However, the broader differential found 8 generated-output mismatches among 55 valid long-context cases. The mismatches changed actual text and completion lengths, not only internal tensors or SSE chunk boundaries. The runtime candidate was removed, the isolated service was stopped, and production remains on exact OPT-08 SDPA.
