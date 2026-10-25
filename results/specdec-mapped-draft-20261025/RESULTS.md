# Cache-Transfer Speculative Decoding: Ultravox 70B verifier + 8B draft

Date: 2026-10-25. Nodes: 2x Lambda `gpu_4x_h100_sxm5` (192.222.53.65, 192.222.53.87).
Campaign recreated from scratch: 455 paired NF4-70B/BF16-8B audio caches captured in parallel
(8 GPU lanes, ~3 min), NF4-aware ridge mapper (`normalized-k2-ridge-10`, K=2, lambda=10,
train 0-319) refit, validation 320-383 accuracy 78.1% transfer vs 75.0% native 8B.

## Question

Does initializing the 8B draft from the 70B's prompt KV (through our trained mapper)
make the draft agree with the 70B verifier more often than the 8B's own audio prefill?

## Setup

- Verifier: Ultravox v0.5 Llama 3.3 70B, NF4, GPU0. Always authoritative: its own audio
  prefill, greedy. Committed tokens are always native-70B decisions.
- Draft: Ultravox v0.5 Llama 3.1 8B, BF16, GPU1.
  - Arm B `native-8B draft`: draft does its own audio prefill (conventional spec decode).
  - Arm C `mapped-8B draft`: draft KV built from the verifier's cache via the packed mapper.
- 128 forced tokens, greedy, constant proposal length k. 1 warmup sample per lane.
- Benchmarks: VoiceBench OpenBookQA indices 355-454 (100 samples) and a seeded
  100-sample draw from all VoiceBench MMSU subjects (manifests frozen in
  `~/ultravox_campaign/specdec/manifest-*.json`).
- Four lanes in parallel across 16 H100s: OBQA k=2/k=4/k=8, MMSU k=4.

## Results (medians over 100 samples per lane)

### OpenBookQA, k=4

| Arm | Accuracy | Acceptance | TTFT ms | Decode TPS | Total ms |
|---|---:|---:|---:|---:|---:|
| Native 70B | 85.0% | - | 260 | 13.85 | 9506 |
| Spec: native-8B draft | 84.0% | 80.8% | 527 | 15.33 | 8674 |
| Spec: mapped-8B draft | 84.0% | 77.5% | 524 | 14.64 | 9062 |

### OpenBookQA, k=8

| Arm | Accuracy | Acceptance | TTFT ms | Decode TPS | Total ms |
|---|---:|---:|---:|---:|---:|
| Native 70B | 85.0% | - | 264 | 13.25 | 9927 |
| Spec: native-8B draft | 84.0% | 69.3% | 632 | 17.23 | 7758 |
| Spec: mapped-8B draft | 84.0% | 68.0% | 627 | 16.72 | 7986 |

### OpenBookQA, k=2

| Arm | Accuracy | Acceptance | TTFT ms | Decode TPS | Total ms |
|---|---:|---:|---:|---:|---:|
| Native 70B | 85.0% | - | 244 | 17.37 | 7615 |
| Spec: native-8B draft | 84.0% | 88.4% | 396 | 16.89 | 7875 |
| Spec: mapped-8B draft | 84.0% | 86.0% | 392 | 16.53 | 8035 |

### MMSU, k=4

| Arm | Accuracy | Acceptance | TTFT ms | Decode TPS | Total ms |
|---|---:|---:|---:|---:|---:|
| Native 70B | 59.0% | - | 263 | 17.51 | 7572 |
| Spec: native-8B draft | 59.0% | 72.2% | 502 | 15.15 | 8769 |
| Spec: mapped-8B draft | 59.0% | 60.5% | 495 | 13.08 | 10089 |

Mean acceptance, mapped minus native draft: OBQA k=2 -2.9, k=4 -4.9, k=8 -4.9,
MMSU k=4 -8.4 points.

## Conclusions

1. **The hypothesis is falsified as tested.** The mapped cache made the draft a *worse*
   proposer than its own native audio prefill in every lane, and the gap widened
   out-of-domain (MMSU -8.4 points mean acceptance). The ridge mapper preserves
   task-relevant state (the earlier +12.7 accuracy result) but adds enough
   trajectory-level error to lower token-by-token agreement with the 70B.
2. Conventional speculative decoding worked and was exact-quality: best total-latency
   win was native-8B draft at k=8 (7758 vs 9927 ms, **1.28x faster** than native 70B,
   17.23 vs 13.25 TPS). The mapped draft was also faster than native 70B at k=8 but
   never beat the conventional draft.
3. Spec TTFT costs ~250-370 ms extra over native 70B (draft setup + first verification
   round); the mapped draft's setup is slightly cheaper than native draft prefill
   (~3-7 ms median), far too small to matter.
4. Accuracy parity (84-85%, 59%) across arms confirms verification keeps quality at the
   70B level. Exactness probe: the native-70B arm was bitwise-stable across the k4 and
   k8 lane processes (100/100 identical outputs), so the 63-78/100 token-exact rates are
   not cross-run nondeterminism. They come from the k-token verification forward's NF4
   numerics differing from 1-token decode (batch-shape sensitivity), flipping greedy
   near-ties mid-sequence. Of 59 non-exact OBQA-k4 arm-runs, only 2 changed the final
   answer letter.
5. If cache-initialized drafting is to win, the mapper must be trained on
   **rollout/token agreement with the verifier**, not cache reconstruction + task
   accuracy. That is the concrete next experiment.

## Artifacts

- Per-sample JSON + summaries: `~/ultravox_campaign/specdec/{obqa-k2,obqa-k4,obqa-k8,mmsu-k4}/` on the two nodes.
- Consolidated lane summaries: `results/specdec-mapped-draft-20261025/lanes.json` (this directory).
- Driver: `~/ultravox_campaign/specdec/driver.py` (both nodes); mapper
  `~/ultravox_campaign/ridge-arms-nf4/normalized-k2-ridge-10-train0-319-eval320-383.safetensors`
  (sha256 `f0e3174955f057bd41714d63373ebc28f78ba0c6dd710b75d8d92f83168e9e1e`).
- Validation gate: transfer 50/64 (78.1%) vs native 48/64 (75.0%) on indices 320-383.
  Lower than the 20260830 campaign's 87.5% (56/64); fresh captures and quantization
  state differ, so mapped-draft acceptance might improve a few points with a
  better-validated mapper, but the deficit direction was consistent across all lanes.
