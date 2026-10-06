# Development v4 results — rejected

These are independently validated, development-only results for the Llama 3.1
8B → Qwen2.5 72B cache translator. They are synthetic box-record recall, not a
final evaluation. The selected fresh-training checkpoint is step 512
(`f0ef2e3d25d13a61e2fe7dc1fe186d90552eb3423e5c5346ad208073c67d6e8e`).

The protocol audit passed over 3,840 paired raw rows, but scientific acceptance
rejected this run on one gate: at 8K, unchanged-answer `wrong_source` control
accuracy was 43/48 (89.58%), below its 90% threshold. The ordinary exact-recall
counts were native/dense/sparse: 63/61/61 at 1K, 63/61/61 at 2K, 64/61/61 at
4K, and 64/62/62 at 8K. Dense and sparse had exact generated-token and EOS
parity.

Each length has 64 questions drawn from 8 shared fact sets × 8 questions, so no
independent-question Wilson intervals are shown. Training used contexts up to
1K; the 2K–8K points extrapolate beyond training.

![Development v4 quality](development-v4-quality.png)

![Development v4 latency](development-v4-latency.png)

| Context | Native | Dense / sparse | Sparse vs native savings |
| --- | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 61/64 (95.31%) | 48.93% |
| 2K | 63/64 (98.44%) | 61/64 (95.31%) | 65.18% |
| 4K | 64/64 (100.00%) | 61/64 (95.31%) | 72.53% |
| 8K | 64/64 (100.00%) | 62/64 (96.88%) | 76.27% |

The latency values are median total first-logit measurements over 192 paired
timings per length (64 questions × 3 repeats), including fresh source prefill
and cold metadata. Native, dense, and sparse retain the same three-H100 receiver
placement. Transfer additionally uses one H100 for Llama/mapper work, so these
are per-request latency measurements rather than equal-total-GPU throughput
claims.

Source: [independent v4 development audit](remote-evidence/independent-development-validation-v4.json),
SHA256 `10582f592659d868910695e8233af6573a860b0e7fe4c2b082678783eabf1ca3`.
