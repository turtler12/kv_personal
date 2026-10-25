# TTFT vs context scaling (2026-10-24)

Quick, non-rigorous TTFT measurements for the transfer-benchmarks page.
Script: `tools/ttft_scaling.py` (HF forwards, bf16 — Mistral-Medium FP8 as shipped,
device_map auto, sdpa, p50 of 2 reps after 1 warmup).

Transfer TTFT = source prefill + per-layer linear KV map (random weights, same
FLOPs as a trained map) + one boundary token on the target with the mapped cache.
Timing-only: the random map says nothing about quality.

| pair | host | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| Ministral-3-3B → Mistral-Medium-3.5-128B | 4xH100 53.87 | 3289/351 (9.4x) | 7467/621 (12.0x) | 18208/1412 (12.9x) | 49823/4013 (12.4x) |
| Qwen3-1.7B → Qwen3-4B | 4xH100 hannah | 231/166 (1.4x) | 568/328 (1.7x) | 1577/772 (2.0x) | ctx limit |
| Qwen3-1.7B → Qwen3-8B | 4xH100 hannah | 328/169 (1.9x) | 770/332 (2.3x) | 2013/780 (2.6x) | ctx limit |
| Qwen3-1.7B → Qwen3-14B | 4xH100 hannah | 525/175 (3.0x) | 1222/337 (3.6x) | 3153/784 (4.0x) | ctx limit |
| Qwen3-1.7B → Qwen3-32B | 4xH100 hannah | 1191/210 (5.7x) | 2827/385 (7.3x) | 7340/853 (8.6x) | ctx limit |
| Qwen3.5-4B → Qwen3.8-27B | H100 (1-GPU target; 32K native on 52.111 2xH100) | 1647/839 (2.0x) | 3471/1572 (2.2x) | 7943/3344 (2.4x) | native OOM 1-GPU |

Values are native_ms/transfer_ms (speedup). Raw JSON in this directory.
Caveats: single prompt shape, HF research path (no vLLM/chunked prefill), 2 reps,
27B pair ran target on one GPU (except the 32K native fill on 2xH100), Qwen3
pairs capped at 32K by max_position_embeddings 40960.

## v2 rerun (same day): four-phase breakdown

`v2/` re-measures every pair with transfer time split into **source prefill /
KV map matmul / cross-GPU cache move / first-token decode** (the v1 "boundary"
phase mixed move+decode). Same protocol. Totals agree with v1 within noise.
Example (Ministral→Medium-128B @32K): 1131 + 39 + 62 + 213 ms. The 27B pair's
v2 run used chunked source prefill, so its absolute prefill numbers are
slightly faster than v1. Mistral 64K transfer OOMed in v2 (use v1's value).
