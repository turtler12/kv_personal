# Stage-1 qwen3.5-0.8b__qwen3.5-4b:sup1k: partial results (1x H200 pod stopped 2026-10-21 ~20:45 UTC)

## Source Gram spectrum (moments 306ba4d6e08997fe, one source DeltaNet layer block, eig / max eig)
| slot (src pos) | idx 0 | 255 | 511 | 1023 | 1024 | 1100 | 1535 | 2047 | #eig > 1e-4 max | mean diag |
|---|---|---|---|---|---|---|---|---|---|---|
| q_pre (0) | 1 | 2.9e-4 | 1.1e-4 | 7.7e-6 | 4.6e-8 | 1.8e-9 | -4.2e-10 | -9.0e-8 | 544 | 6.4e5 |
| q_pre (8) | 1 | 2.9e-4 | 8.9e-5 | 3.5e-6 | 4.8e-8 | 3.0e-9 | 5.8e-12 | -4.6e-8 | 484 | 5.1e5 |
| k_pre (0) | 1 | 3.8e-4 | 1.5e-4 | 9.2e-6 | 5.4e-8 | 1.6e-9 | -5.7e-10 | -9.9e-8 | 612 | 4.6e5 |
| k_pre (8) | 1 | 2.4e-4 | 7.3e-5 | 3.5e-6 | 7.8e-8 | 1.8e-9 | -1.4e-11 | -2.6e-8 | 436 | 4.7e5 |
| v_pre (0) | 1 | 7.0e-5 | 2.3e-5 | 1.2e-6 | 3.3e-8 | 3.7e-9 | 1.7e-10 | -5.5e-8 | 192 | 8.5e5 |
| v_pre (8) | 1 | 4.7e-4 | 1.6e-4 | 5.6e-6 | 3.1e-8 | 6.8e-10 | -8.1e-11 | -9.4e-9 | 631 | 2.0e5 |
| k attn (0), width 512 | 1 | 7.3e-4 | 1.4e-6 (idx 511) | | | | | | 449 | 8.9e5 |

Rank cliff at index 1024 = Qwen3.5-0.8B hidden_size (each 2048-wide pre-projection slot is a linear image of the
1024-dim normalized input). Null-space eigenvalues are accumulation noise, some negative; lam = 0.01 vs mean diagonal
~5e5. Every stage-1 record has solve_fallbacks = {"lu": 72} = 24 target DeltaNet layers x (q_pre, k_pre, v_pre):
Cholesky failed on all of them and LU solved indefinite near-singular systems.

## One held-out doc (doc 0, 32768 tokens, 6 maps nu 1..6 = 95.2 GiB fp32, not device-resident -> staged per doc)
| process | held-out doc s | source capture s | receiver capture s | H2D of all 6 maps s |
|---|---|---|---|---|
| running sweep (torch-fallback conv) | ~56-61 (1961 s / 32 docs) | | | |
| new process, fused conv, same code (maps staged twice per doc) | 59.5 | 1.07 | 1.60 | 34.8 |
| new process, fused conv, maps staged once per doc (nrmse.py fix) | 31.4 | 0.99 | 1.45 | 18.9 |

Boundary NLL of doc 0, same maps (sweep process, torch-fallback conv -> new process, fused conv):
nu1 9.90 -> 14.58, nu2 11.00 -> 13.03, nu3 3.84 -> 6.82, nu4 8.95 -> 12.27, nu5 11.20 -> 12.95, nu6 13.58 -> 9.35.
Fused and stage-once runs agree exactly with each other (same process type).
