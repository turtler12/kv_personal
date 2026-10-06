# Development v7 results — scientifically rejected

These strict-audit, development-only results evaluate a Llama 3.1 8B → Qwen2.5
72B cache translator on synthetic 8-record box recall. This is not a final
benchmark. Quality and timing use selected checkpoint step 384
(`4d19a9c67ff1c055a02c0f2e6a67dfce9c0606f5f26ee430eb9ed588a783e3b2`).

The independent audit marked the 3,840 raw-row evidence chain protocol-valid,
but scientific acceptance rejected the run. All timing logits are finite, yet
exact dense/sparse generated-token and EOS parity fails: 3 repeated rows
for one 1K question (3 rows). Primary transfer-quality
and counterfactual-control gates also fail. These latency observations therefore
make no final-quality or deployment claim.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation. The
CPU tokenizer audit measured target prefix-token ranges: 1K: 1024–1031, 2K: 2048–2055, 4K: 4096–4103, 8K: 8192–8199.

![Development v7 quality](development-v7-quality.png)

![Development v7 latency](development-v7-latency.png)

| Context | Native exact | Dense exact | Sparse exact | Sparse vs native median savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 61/64 (95.31%) | 60/64 (93.75%) | 48.73% |
| 2K | 63/64 (98.44%) | 62/64 (96.88%) | 62/64 (96.88%) | 65.12% |
| 4K | 64/64 (100.00%) | 61/64 (95.31%) | 61/64 (95.31%) | 72.47% |
| 8K | 64/64 (100.00%) | 60/64 (93.75%) | 60/64 (93.75%) | 76.27% |

Failed acceptance gates: `dense_sparse_generated_token_eos_exact, length_1024_sparse_accuracy_at_least_95pct, length_8192_changed_wrong_source_accuracy_at_least_90pct, length_8192_native_sparse_gap_at_most_5pp, length_8192_sparse_accuracy_at_least_95pct, length_8192_unchanged_wrong_source_accuracy_at_least_90pct, length_8192_wrong_source_counterfactual_at_least_90pct`.

Median total first-logit latency uses 192 paired timings per length (64
questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work, so these are per-request
first-logit latency comparisons, not equal-total-GPU throughput comparisons;
they do not measure generated-answer end-to-end latency.

Source: [independent v7 development audit](remote-evidence/independent-development-validation-v7.json),
SHA-256 `be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9`; and [CPU tokenizer audit](remote-evidence/campaign-v7-development-tokenizer-audit.json),
SHA-256 `4222837597732da7fdb7ba08ea0afa37347d44776f29e9e48e9806f7ea2e46f7`.
