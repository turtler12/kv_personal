# Development v3 results — rejected

These figures summarize the independently validated development-only recovery
run, not a final result. The protocol audit passed, while scientific acceptance
failed: sparse accuracy missed 95% at every length, the native–sparse gap failed
at 2K/4K/8K, and the 8K unchanged wrong-source control failed. Dense/sparse
exact generated-token and EOS parity passed, as did positive 8K sparse savings.

The selected mapper checkpoint is step 512
(`35013d2a831027cb0ec41e800d0f5323c01b2d5fe018ec462fe52104bd7100da`).
Each length contains 64 development questions from 8 shared fact sets × 8
questions; the fact sets are reused across lengths. This is synthetic
box-record recall. Training used contexts up to 1K, so the 2K–8K points are
length extrapolations.

![Development quality](development-v3-quality.png)

![Development latency](development-v3-latency.png)

| Context | Native | Dense | Sparse | Sparse vs native savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 60/64 (93.75%) | 60/64 (93.75%) | 48.61% |
| 2K | 63/64 (98.44%) | 58/64 (90.63%) | 58/64 (90.63%) | 65.04% |
| 4K | 64/64 (100.00%) | 58/64 (90.63%) | 58/64 (90.63%) | 72.46% |
| 8K | 64/64 (100.00%) | 59/64 (92.19%) | 59/64 (92.19%) | 76.25% |

The latency figure shows median total first-logit latency over 192 paired
measurements per length (64 questions × 3 repeats). It includes fresh source
prefill and cold metadata; native, dense, and sparse use the same 3-GPU receiver
placement (three receiver H100s). Transfer also uses one H100 for the Llama
source/mapper, so these are per-request first-logit latency comparisons, not
equal-total-GPU throughput claims. No error bars are shown because treating the
64 shared-fact questions as independent would overstate precision.

Source: [independent development audit](remote-evidence/independent-development-validation-v1.json),
SHA256 `1daec8809dfb6d2f3a6aa682f859851cb6607afc3061ea08109fbbd91bb17967`.
