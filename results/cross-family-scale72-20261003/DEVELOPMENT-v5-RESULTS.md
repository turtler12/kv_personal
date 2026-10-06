# Development v5 results — scientifically rejected

These are strict-audit, development-only results for the Llama 3.1 8B → Qwen2.5
72B cache translator. They use synthetic 8-record box-recall, not a final
benchmark. Quality and timing both use selected checkpoint step 384
(`1c5251b00aaaea14b31e348fa5929395d1d5d894a49e1d229716918cd932ecc6`).

The protocol audit accepted the evidence chain over 3,840 paired raw rows, but
scientific acceptance rejected the run. Transfer quality collapses beyond the
1K training range, dense/sparse generated-token and EOS parity fails in 84 of
768 comparisons, and all four lengths fail `wrong_source` changed and unchanged
counterfactual gates. This document does not make a success claim from the
latency savings.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation. The
CPU tokenizer audit measured target prefix-token ranges of 1024–1031,
2048–2055, 4096–4103, and 8192–8199 (source: 1049–1056, 2073–2080,
4121–4128, and 8217–8224 respectively).

![Development v5 quality](development-v5-quality.png)

![Development v5 latency](development-v5-latency.png)

| Context | Native exact | Dense exact | Sparse exact | Dense/sparse token-EOS mismatches | Sparse vs native median savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 54/64 (84.38%) | 54/64 (84.38%) | 3/192 | 48.80% |
| 2K | 63/64 (98.44%) | 33/64 (51.56%) | 33/64 (51.56%) | 24/192 | 65.13% |
| 4K | 64/64 (100.00%) | 41/64 (64.06%) | 41/64 (64.06%) | 0/192 | 72.47% |
| 8K | 64/64 (100.00%) | 1/64 (1.56%) | 1/64 (1.56%) | 57/192 | 76.28% |

The wrong-source counterfactual control also fails sharply. Changed/unchanged
counterfactual correctness is 11/16 and 41/48 at 1K; 10/16 and 31/48 at 2K;
10/16 and 30/48 at 4K; and 1/16 and 0/48 at 8K. The minimum for both groups is
90%.

Median total first-logit latency is measured from 192 paired timings per length
(64 questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work, so these are per-request latency
comparisons, not equal-total-GPU throughput comparisons.

Source: [independent v5 development audit](remote-evidence/independent-development-validation-v5.json),
SHA-256 `38ebdab6e92188c5455542de44178d3acfdd2ada90d089052a00c2932aa54d86`; and
[CPU tokenizer audit](remote-evidence/campaign-v5-development-tokenizer-audit.json),
SHA-256 `9ba505c04e36b3cef147e3edf25100876b10aea74bc55153ab7633e422e66d5d`.
