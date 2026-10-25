# Plan: Cache-Transfer Speculative Decoding (Ultravox 70B verifier + mapped 8B draft)

Status: **awaiting approval**. Nothing runs until you confirm.

## Goal

Test whether our 70B→8B KV-mapped 8B ("better 8B") is a stronger speculative draft for the 70B verifier than the native 8B, measured by acceptance rate and end-to-end latency on real benchmarks.

## Hardware

- Lambda 2× H100 80GB node. **Blocker: current instance IP needed; `ant-h100` (192.222.53.251) is unreachable.**
- GPU 0: Ultravox 70B NF4 (verifier + KV source). GPU 1: frozen Ultravox 8B BF16 (draft) + packed NF4-aware mapper (existing artifact `normalized-k2-ridge-10`, digest `d719e887...`).

## Arms (same prompts, greedy, k=4 draft tokens, standard leftmost-mismatch verification)

| Arm | Draft | Verifier |
|---|---|---|
| A. Native 70B | none | 70B autoregressive (baseline) |
| B. Conventional spec | native 8B (own prefill) | 70B |
| C. **Mapped spec** | 8B initialized from mapped 70B KV cache | 70B |

All arms reuse the 70B prompt KV for verification, so arm C gets the draft cache nearly free (mapping ~23 ms).

## Implementation steps

1. Reuse `ultravox_transfer` greedy rollout + capture code; add a `speculative_generate(draft_kv, target_kv, k)` loop with per-step acceptance logging and KV rollback for both caches.
2. Validate on 5 dev samples: exactness of arm A vs HF generate, and that arm B/C outputs match 70B greedy output token-for-token (spec decoding must be lossless).
3. Run benchmarks.

## Benchmarks (100 samples each, sealed indices, 128 max new tokens)

| Benchmark | What it tests |
|---|---|
| VoiceBench OpenBookQA (audio) | our existing domain, longer free-form answers |
| VoiceBench MMSU (audio) | out-of-training-domain generalization |

## Metrics per arm

- Acceptance rate and mean accepted tokens per verification step (B vs C is the key comparison)
- End-to-end latency and decode TPS (median, 5 warmups excluded)
- TTFT
- Output exactness vs native 70B greedy (must be 100% for B and C)
- Task accuracy (sanity: identical to 70B since spec is lossless)

## Success criteria

- C acceptance rate > B by a measurable margin (hypothesis: mapped cache state increases agreement)
- C total latency < A (otherwise spec setup overhead dominates)
- Report honestly if C ≤ B: that falsifies the "cache distillation helps drafting" hypothesis

## Est. effort

~2–3 h implementation + validation, ~2–3 h GPU benchmarking (both models resident, 200 samples × 3 arms).

## Open questions for you

1. Current Lambda node IP?
2. OK with k=4 fixed, or sweep k ∈ {2,4,8}? (sweep adds ~1 h)
3. OpenBookQA + MMSU as the two benchmarks, or swap one?
