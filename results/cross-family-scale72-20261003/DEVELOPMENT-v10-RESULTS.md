# Development v10 results — scientifically rejected

These strict-audit, development-only results evaluate a residual-only Llama 3.1
8B → Qwen2.5 72B cache translator on synthetic 8-record box recall. This is not a final
benchmark or a fresh-final result. Quality and timing use selected checkpoint step 512
(`2a56276243304a757e024b9cf711f36227776c84bcab05b24f3075b9b61f29f9`).

The independent audit marked the 3,840 raw-row evidence chain protocol-valid and
confirmed scientific rejection. All timing logits are finite. Exact
dense/sparse generated-token and EOS parity fails for 3 repeated rows across 8K=3. Development evidence does
not make a fresh-final quality or deployment claim.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation. The
CPU tokenizer audit measured target prefix-token ranges: 1K: 1024–1031, 2K: 2048–2055, 4K: 4096–4103, 8K: 8192–8199.

![Development v10 quality](development-v10-quality.png)

![Development v10 latency](development-v10-latency.png)

| Context | Native exact | Dense exact | Sparse exact |
| --- | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 61/64 (95.31%) | 61/64 (95.31%) |
| 2K | 63/64 (98.44%) | 61/64 (95.31%) | 61/64 (95.31%) |
| 4K | 64/64 (100.00%) | 58/64 (90.62%) | 58/64 (90.62%) |
| 8K | 64/64 (100.00%) | 57/64 (89.06%) | 58/64 (90.62%) |

| Context | Native median ms | Dense median ms | Sparse median ms | Sparse vs native savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 252.44 | 132.52 | 130.08 | 48.50% |
| 2K | 513.82 | 189.00 | 179.43 | 65.07% |
| 4K | 1039.23 | 327.57 | 286.39 | 72.44% |
| 8K | 2179.65 | 679.74 | 517.82 | 76.23% |

Failed acceptance gates: `dense_sparse_generated_token_eos_exact, length_1024_changed_wrong_source_accuracy_at_least_90pct, length_4096_changed_wrong_source_accuracy_at_least_90pct, length_4096_native_sparse_gap_at_most_5pp, length_4096_sparse_accuracy_at_least_95pct, length_8192_changed_wrong_source_accuracy_at_least_90pct, length_8192_native_sparse_gap_at_most_5pp, length_8192_sparse_accuracy_at_least_95pct`.

Median total first-logit latency uses 192 paired timings per length (64
questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work (four total versus three for native), so these are per-request
first-logit latency comparisons, not equal-total-GPU throughput comparisons;
they do not measure generated-answer end-to-end latency.

Source: [independent v10 development audit](remote-evidence/independent-development-validation-v10.json),
SHA-256 `25c55a7d76d1f96684fb019798fe6964a61db1e2df8edc68641da0f3a0cda51d`; and [CPU tokenizer audit](remote-evidence/campaign-v10-development-tokenizer-audit.json),
SHA-256 `f89968ce93406a3796af3e28c075522fa288545a61dab3d7c0c324b781c6f12d`.
