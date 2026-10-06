# Development v13 results — scientifically rejected

These strict-audit, development-only results adaptively evaluate one immutable inherited V11
trajectory for a Llama 3.1 8B → Qwen2.5 72B cache translator on synthetic 8-record box recall.
This is not a final
benchmark or a fresh-final result. Quality and timing use selected checkpoint step 1024
(`3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5`).

V13 did not rerun or mutate training. Before evaluation outcomes were seen, its adoption record
amended the proof policy after the original cross-run step-512 exactness requirement failed. The
replacement policy accepts the recorded execution lineage without claiming cross-run step-512
identity or a causal effect from the second training pass. The CPU-only adoption proof verifies
step-0 state equality, finite inherited checkpoint tensors, bit-identical frozen state across all
nine inherited checkpoints [0, 128, 256, 384, 512, 640, 768, 896, 1024], and independently observed within-arm backward/update
nondeterminism without substituting a numeric tolerance. Adoption SHA-256: `adad7bbcca63216757445dc7fce0a3cfbc5a9cc1551616aa0c03d04edebc68dc`;
proof SHA-256: `68971c98dab3ff55d4823495f04a9dda86e03a96d49834a9f5e7a0ea3dce5eb4`.

The independent audit marked the 3,840 raw-row evidence chain protocol-valid and
confirmed scientific rejection. All timing logits are finite. Exact dense/sparse generated-token and EOS parity
fails for 3 repeated rows across 8K=3. Development evidence does not make a fresh-final quality or deployment claim.
The independent CPU audit re-decoded all4,608 selection rows and3,840 paired rows
with the pinned target tokenizer. The producer omits terminal EOS IDs: validation
checks the recorded termination flag and forward/cache geometry but cannot
recover or independently verify the omitted terminal ID from the saved rows.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No independent-question
confidence intervals are shown because those questions are not independent. Training used contexts
up to 1K; 2K–8K are extrapolation. The CPU tokenizer audit measured target prefix-token ranges:
1K: 1024–1031, 2K: 2048–2055, 4K: 4096–4103, 8K: 8192–8199.

![Development v13 quality](development-v13-quality.png)

![Development v13 latency](development-v13-latency.png)

| Context | Native exact | Dense exact | Sparse exact |
| --- | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 63/64 (98.44%) | 63/64 (98.44%) |
| 2K | 63/64 (98.44%) | 61/64 (95.31%) | 61/64 (95.31%) |
| 4K | 64/64 (100.00%) | 60/64 (93.75%) | 60/64 (93.75%) |
| 8K | 64/64 (100.00%) | 58/64 (90.62%) | 57/64 (89.06%) |

| Context | Native median ms | Dense median ms | Sparse median ms | Sparse vs native savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 252.80 | 134.02 | 131.38 | 48.07% |
| 2K | 512.93 | 189.38 | 179.80 | 64.94% |
| 4K | 1039.74 | 328.32 | 286.89 | 72.39% |
| 8K | 2180.55 | 680.84 | 518.55 | 76.22% |

Failed acceptance gates: `dense_sparse_generated_token_eos_exact, length_2048_changed_wrong_source_accuracy_at_least_90pct, length_4096_changed_wrong_source_accuracy_at_least_90pct, length_4096_native_sparse_gap_at_most_5pp, length_4096_sparse_accuracy_at_least_95pct, length_8192_native_sparse_gap_at_most_5pp, length_8192_sparse_accuracy_at_least_95pct`.

Failed control gates: `dense_sparse_generated_token_eos_exact, length_2048_changed_wrong_source_accuracy_at_least_90pct, length_4096_changed_wrong_source_accuracy_at_least_90pct`.

Median total first-logit latency uses 192 paired timings per length (64 questions × 3 repeats),
including fresh source prefill and cold metadata. Native, dense, and sparse share the same three-H100
Qwen receiver placement. Transfer adds one H100 for Llama/mapper work (four total versus three for
native), so these are per-request first-logit latency comparisons, not equal-total-GPU throughput;
they do not measure generated-answer end-to-end latency.

Source: [independent v13 development audit](remote-evidence/independent-development-validation-v13.json),
SHA-256 `949881f84ff73fffa3dd0528d69c556fbcbf6f12cc57875ed6c5a533ad22486a`; [CPU tokenizer audit](remote-evidence/campaign-v13-development-tokenizer-audit.json),
SHA-256 `f0fa2b82a124e5703d67bdbd211f2181a052f7b3b578821ffa6096108328a4d4`; [adaptive adoption record]
(remote-evidence/campaign-v13/adoption.json), SHA-256 `adad7bbcca63216757445dc7fce0a3cfbc5a9cc1551616aa0c03d04edebc68dc`; [CPU-only adoption proof]
(remote-evidence/campaign-v13/adoption-proof.json), SHA-256 `68971c98dab3ff55d4823495f04a9dda86e03a96d49834a9f5e7a0ea3dce5eb4`; and
[independent actual-token decode audit]
(remote-evidence/campaign-v13-generated-token-decode-audit-v1.json), SHA-256 `639244383ad5a3775c7a56042df120c7c82369136f8866e562c9b42a567c89da`.
