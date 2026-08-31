# Overnight audio KV-transfer optimization

**Started:** 2026-08-31 06:56 UTC  
**Budget:** 10 hours on two NVIDIA H100 80GB GPUs  
**Goal:** preserve large-model audio quality while decoding near the small model's speed, then reproduce the approach for two practical smaller-model pairs.

## Rules

1. Preserve unrelated GPU jobs and queue behind them.
2. Pin every model, dataset, code revision, seed, and command.
3. Tune only on development/selection data. Do not repeatedly select against the untouched final set.
4. Promote candidates only after native-small, transferred, and native-large comparisons.
5. Record failures and negative results, not only wins.
6. Keep raw trials, checkpoints, and hashes. Model loading is excluded from warm latency but reported separately.

## Starting 70B → 8B result

VoiceBench OpenBookQA untouched indices 384–454, 71 examples:

| Arm | Accuracy | Audio + 128-token latency | Decode throughput |
| --- | ---: | ---: | ---: |
| Native Ultravox 8B | 49/71 (69.0%) | 2.04 s | 63.82 tok/s |
| Existing 70B → 8B transfer | 58/71 (81.7%) | 2.34 s | 63.64 tok/s |
| Native Ultravox 70B | 64/71 (90.1%) | 8.85 s | 14.63 tok/s |

The current ridge map uses normalized-depth two-source-layer features, separate key/value affine maps, ridge λ=10, and 320 training samples. It recovers 12.7 accuracy points over native 8B while retaining 99.7% of native-8B decode throughput. The remaining quality gap is 8.5 points. The main latency penalty is transferred TTFT, not autoregressive decode.

## Candidate smaller-model work

Existing same-family Ultravox v0.5 infrastructure supports 8B → 1B and 70B → 1B, including native 1B benchmarking, cache capture, ridge fitting, a leakage-safe nonlinear residual trainer, and 1B-draft/8B-verifier speculation. Final pair selection will follow compatibility and deployment relevance review rather than convenience alone.

## Experiment queue

1. Audit current mapper and residual artifacts, then rank quality bottlenecks.
2. Screen 70B → 8B mapper improvements on selection data: layer neighborhoods, K/V-specific regularization, residual rank/gating, token weighting, and boundary repair.
3. Promote the best 70B → 8B candidate to the untouched final set once.
4. Train and evaluate practical smaller pair A.
5. Train and evaluate practical smaller pair B.
6. Run paired quality, latency, and robustness confirmation for finalists.

## Live log

- **06:56 UTC:** Campaign initialized. A pre-existing two-GPU Qwen speculative-decoding job (PID 266679) currently owns both H100s, using about 21.4 GiB and 44.2 GiB. It is unrelated to this audio campaign and will not be interrupted. CPU-side audit and experiment preparation continue while the audio jobs queue.
- **06:58 UTC:** Confirmed the frozen 70B → 8B baseline and found reusable same-family 8B → 1B and 70B → 1B capture, ridge, residual, native, and speculative tooling.

## Current lessons

- The existing large-to-small audio transfer already achieves the primary decode-speed goal. Quality and TTFT are the optimization targets.
- Repeatedly tuning against the 71-example untouched set would invalidate the result. Screens must use the existing development/selection split or a newly frozen tuning split.
- Smaller-pair work should reuse compatible tokenizers, RoPE handling, and same-family Ultravox checkpoints whenever possible.

## Next experiments

1. Wait for exclusive access to both GPUs without killing PID 266679.
2. Inventory existing 70B → 8B nonlinear residual validation and reconstruction artifacts.
3. Freeze promotion thresholds and launch the cheapest high-information mapper ablations first.
