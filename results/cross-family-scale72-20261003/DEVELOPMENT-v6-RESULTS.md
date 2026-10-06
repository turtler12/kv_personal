# Development v6 results — scientifically rejected

These strict-audit, development-only results evaluate a Llama 3.1 8B → Qwen2.5
72B cache translator on synthetic 8-record box recall. This is not a final
benchmark. Quality and timing use selected checkpoint step 384
(`7ebcaab363ef0011c232d3dff411589c22ef2a92a4856ae6ba336eb54e0ab15b`).

The independent protocol audit accepted the evidence chain over 3,840 paired
raw rows, but scientific acceptance rejected the run. Dense/sparse
generated-token and EOS parity is exact and all timing logits are finite; the
primary transfer-quality and counterfactual-control gates still fail. The
latency observations therefore make no final-quality or deployment claim.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation.
The CPU tokenizer audit measured target prefix-token ranges: 1K: 1024–1031, 2K: 2048–2055, 4K: 4096–4103, 8K: 8192–8199.

![Development v6 quality](development-v6-quality.png)

![Development v6 latency](development-v6-latency.png)

| Context | Native exact | Dense exact | Sparse exact | Sparse vs native median savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 61/64 (95.31%) | 61/64 (95.31%) | 48.67% |
| 2K | 63/64 (98.44%) | 59/64 (92.19%) | 59/64 (92.19%) | 65.08% |
| 4K | 64/64 (100.00%) | 60/64 (93.75%) | 60/64 (93.75%) | 72.47% |
| 8K | 64/64 (100.00%) | 59/64 (92.19%) | 59/64 (92.19%) | 76.26% |

Failed acceptance gates: `length_2048_native_sparse_gap_at_most_5pp, length_2048_sparse_accuracy_at_least_95pct, length_4096_native_sparse_gap_at_most_5pp, length_4096_sparse_accuracy_at_least_95pct, length_8192_changed_wrong_source_accuracy_at_least_90pct, length_8192_native_sparse_gap_at_most_5pp, length_8192_sparse_accuracy_at_least_95pct`.

Median total first-logit latency uses 192 paired timings per length (64
questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work, so these are per-request
first-logit latency comparisons, not equal-total-GPU throughput comparisons;
they do not measure generated-answer end-to-end latency.

Source: [independent v6 development audit](remote-evidence/independent-development-validation-v6.json),
SHA-256 `148dd6d167a9be8cb98b029266a6f1ffec778919366d8dbdae83bce9285c8b64`; and [CPU tokenizer audit](remote-evidence/campaign-v6-development-tokenizer-audit.json),
SHA-256 `cf2a952037ae776b49d4c83174c695ef0fcb1a577e07c136f5c6a7bdd75be2ff`.
