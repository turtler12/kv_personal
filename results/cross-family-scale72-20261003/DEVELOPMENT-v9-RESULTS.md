# Development v9 results — scientifically rejected

These strict-audit, development-only results evaluate a Llama 3.1 8B → Qwen2.5
72B cache translator on synthetic 8-record box recall. This is not a final
benchmark or a fresh-final result. Quality and timing use selected checkpoint step 384
(`197abd365013750e7591204e208e117bfa99c4c33d74cd7774dea311cce2ceb7`).

The independent audit marked the 3,840 raw-row evidence chain protocol-valid and
confirmed scientific rejection. All timing logits are finite. Exact
dense/sparse generated-token and EOS parity fails for 3 repeated rows across 8K=3. Development evidence does
not make a fresh-final quality or deployment claim.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation. The
CPU tokenizer audit measured target prefix-token ranges: 1K: 1024–1031, 2K: 2048–2055, 4K: 4096–4103, 8K: 8192–8199.

![Development v9 quality](development-v9-quality.png)

![Development v9 latency](development-v9-latency.png)

| Context | Native exact | Dense exact | Sparse exact |
| --- | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 60/64 (93.75%) | 60/64 (93.75%) |
| 2K | 63/64 (98.44%) | 60/64 (93.75%) | 60/64 (93.75%) |
| 4K | 64/64 (100.00%) | 60/64 (93.75%) | 60/64 (93.75%) |
| 8K | 64/64 (100.00%) | 59/64 (92.19%) | 60/64 (93.75%) |

| Context | Native median ms | Dense median ms | Sparse median ms | Sparse vs native savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 252.81 | 131.52 | 129.32 | 48.84% |
| 2K | 513.56 | 188.62 | 179.07 | 65.12% |
| 4K | 1039.95 | 327.13 | 285.99 | 72.50% |
| 8K | 2179.98 | 679.27 | 517.42 | 76.26% |

Failed acceptance gates: `dense_sparse_generated_token_eos_exact, length_1024_changed_wrong_source_accuracy_at_least_90pct, length_1024_sparse_accuracy_at_least_95pct, length_2048_changed_wrong_source_accuracy_at_least_90pct, length_2048_sparse_accuracy_at_least_95pct, length_4096_changed_wrong_source_accuracy_at_least_90pct, length_4096_native_sparse_gap_at_most_5pp, length_4096_sparse_accuracy_at_least_95pct, length_8192_changed_wrong_source_accuracy_at_least_90pct, length_8192_native_sparse_gap_at_most_5pp, length_8192_sparse_accuracy_at_least_95pct, length_8192_unchanged_wrong_source_accuracy_at_least_90pct, length_8192_wrong_source_counterfactual_at_least_90pct`.

Median total first-logit latency uses 192 paired timings per length (64
questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work (four total versus three for native), so these are per-request
first-logit latency comparisons, not equal-total-GPU throughput comparisons;
they do not measure generated-answer end-to-end latency.

Source: [independent v9 development audit](remote-evidence/independent-development-validation-v9.json),
SHA-256 `5e5e282b73b9a641c1466d9e944a7500ad5a82e0c4bcc7516f720559292a44c6`; and [CPU tokenizer audit](remote-evidence/campaign-v9-development-tokenizer-audit.json),
SHA-256 `8290728524655766779d37f9b606688aa5269709da3a21d24053934a28a34b3b`.
