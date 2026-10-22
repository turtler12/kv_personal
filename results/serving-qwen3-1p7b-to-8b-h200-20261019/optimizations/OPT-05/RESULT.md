# OPT-05 result: compiled source-feature and inverse-RoPE candidate

Status: **REJECTED_SEMANTIC_MISMATCH**
Date: 2026-10-21 PDT, 2026-10-22 UTC
Acceptance hardware: NVIDIA H200
Production baseline: unchanged OPT-00 service

## Decision

Reject the `torch.compile` source-feature formulation and remove its runtime and test changes. The key path violates the preregistered numerical gates. The value path is exact, but it is slower and substantially increases HBM. Production remains on the existing eager source-feature path.

No service or token-parity run was required after the feature-level early rejection. No commit was created.

## Canonical geometry confirmed

The exact Lily G2n8-sup1k mapper is gather mode, not the shared mode described in the earlier playbook:

- Qwen3-1.7B source: 28 layers, 8 KV heads, head dimension 128
- Qwen3-8B target: 36 layers, 8 KV heads, head dimension 128
- each target reads an 8-source-layer relative-depth band
- the union across target layers is all 28 source layers
- packed mode is gather with `nu=8`
- the common source-feature layout is contiguous `[B, T, 28, 1024]`

This geometry finding remains useful even though the candidate is rejected.

## Preregistered decisive gates

The candidate required all of the following before promotion:

- BF16 K and V feature max absolute error at most `0.015625`
- BF16 K and V feature mean absolute error at most `0.001`
- exact shape, stride, dtype, device, and finite values
- at least 20% lower combined K plus V feature p50 at 8,192 and 13,350 tokens
- at least 128 MiB lower peak allocated HBM at 13,350 tokens
- lower 32,768-token key-preparation p50 without OOM
- service parity only after feature-level acceptance

A feature numerical failure was an explicit early rejection condition.

## H200 numerical evidence

| sequence length | key max absolute error | key mean absolute error | value result |
|---:|---:|---:|---|
| 32 | 0.25 | 0.000614636 | exact |
| 1,024 | 0.25 | 0.001200603 | exact |
| 8,192 | 2.0 | 0.001841124 | exact |
| 13,350 | 2.0 | 0.002019179 | exact |
| 32,768 | 2.0 | 0.002317693 | exact |

The key maximum error already exceeds the allowed threshold by 16 times at 32 tokens and 1,024 tokens, then by 128 times at 8,192 tokens and above. Mean key error also fails at every reported length of 1,024 tokens or greater. Shape, stride, dtype, and finiteness checks passed, but the values are not bitwise equal. This is a decisive semantic mismatch in feature preparation itself, before mapper GEMMs or target RoPE.

## H200 performance and memory evidence

| length | key reference p50 | key candidate p50 | key memory delta vs reference | value reference p50 | value candidate p50 | value memory delta vs reference |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.659 ms | 0.720 ms | -168.3 MiB | 0.382 ms | 0.585 ms | +56.0 MiB |
| 8,192 | 3.962 ms | 1.264 ms | -194.0 MiB | 0.689 ms | 2.750 ms | +448.0 MiB |
| 13,350 | 6.495 ms | 1.800 ms | +101.0 MiB | 1.054 ms | 4.341 ms | +730.1 MiB |
| 32,768 | 16.653 ms | 3.979 ms | +1,272.0 MiB | 2.389 ms | 10.302 ms | +1,792.0 MiB |

The value formulation was 1.5x to 4.3x slower and added up to 1.75 GiB of HBM. The key formulation became 3.1x to 4.2x faster at the three longest reported lengths, but added memory at 13,350 and 32,768 tokens. Key speed cannot offset failed numerical acceptance, and its long-context allocation behavior does not meet the memory objective.

The candidate therefore fails on semantics, value-path performance, and memory. A narrow performance gain in the rejected key path is not promotable evidence.

## Code disposition

The experimental changes were removed from:

- `kvt/map_fused.py`
- `kvt/timing.py`
- `tests/kvt/test_timing_modes.py`

The focused candidate test `tests/kvt/test_map_fused_features.py` was removed. The evidence documents are preserved. The existing production code and default behavior are unchanged.

## Evidence provenance

The H200 gate summary was delivered by the H200 runner/coordinator at `2026-10-22T00:17:23Z`. The raw machine-readable result is preserved at `raw/opt05-compiled-features.json`; `raw/README.md` records its environment, scope, and decision mapping. The artifact reports PyTorch 2.8.0+cu128, CUDA 12.8, NVIDIA H200, and 27.389 seconds elapsed.

## Repository hygiene

The pre-existing modified qwen72b files were not edited or reverted. No unrelated qwen72b files were touched. No commit was created.
