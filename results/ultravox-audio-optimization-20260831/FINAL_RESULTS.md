# Ultravox audio KV-transfer campaign results

**Campaign:** 2026-08-31, two H100 80GB GPUs  
**Status:** 70B → 8B prospective VoiceBench acceptance complete and failed; 8B → 1B prospective acceptance and multi-length latency remain blocked by external GPU occupancy  
**Living record:** [`PROGRESS.md`](PROGRESS.md)

## Executive result

The strongest development path remains a co-resident **NF4 Ultravox 70B reader → BF16 Ultravox 8B generator**. The campaign replaced its mapper with a more regularized NF4-aware K=2 ridge fit and added a conservative task-aligned residual that preserved development accuracy while cutting source-teacher KL by 55.8%. However, the prospective VoiceBench result did **not** generalize: it improved MMSU but regressed badly on BBH and IFEval, so it is not promoted as a general-purpose model.

For a practical smaller pair, the campaign trained an official same-release **Ultravox v0.5 8B → v0.5 1B** residual. It raised the transferred 1B development score from 22/64 to **36/64**, versus 17/64 for native 1B and 48/64 for native 8B. This is a large recovery but not yet large-model parity, so it is a research candidate rather than a production-quality replacement.

## Frozen development results

### 70B → 8B

| Arm | OpenBookQA development selection | Other result |
| --- | ---: | --- |
| NF4-aware K=2, λ=100 ridge | **56/64 (87.5%)** | zero invalid outputs; 26.47 ms mean mapping |
| Aggressive residual, anchor 0.05 / scale 0.30 | 54/64 (84.4%) | teacher KL 0.1651; rejected for quality regression |
| Conservative residual, anchor 0.20 / scale 0.15 | **56/64 (87.5%)** | teacher KL 0.1695 vs ridge 0.3834, a **55.8% reduction** |

Historical, now-burned OpenBookQA confirmation for the prior co-resident path:

| Arm | Accuracy | Audio + 128 tokens | Decode throughput |
| --- | ---: | ---: | ---: |
| Native 8B | 49/71 (69.0%) | 2.04 s | 63.82 tok/s |
| 70B → 8B transfer | **58/71 (81.7%)** | **2.380 s** | **59.64 tok/s** |
| Native 70B | 64/71 (90.1%) | 8.85 s | 14.63 tok/s |

The transferred path retained 93.46% of native-8B decode throughput and recovered 12.7 accuracy points over native 8B. These 71 examples have since been reused and are not treated as tonight's prospective evidence.

### Official Ultravox v0.5 8B → 1B

| Arm | OpenBookQA development selection |
| --- | ---: |
| Native 1B | 17/64 (26.6%) |
| Direct K=4, λ=10 ridge | 22/64 (34.4%) |
| Rank-32 supervised residual | 35/64 (54.7%) |
| Rank-8 supervised residual | **36/64 (56.25%)** |
| Native 8B source | 48/64 (75.0%) |

The selected rank-8 residual recovered 14 of the 26 answers between direct ridge and native 8B. Its 3.15 MB checkpoint is much smaller than either model.

## Architecture and training summary

1. Run the large audio model once to create a rich prefix KV cache.
2. Remove source RoPE from keys, leaving position-independent key content. Values need no RoPE removal.
3. For each target layer and KV head, concatenate K selected normalized-depth source layers and fit separate centered ridge maps for keys and values.
4. Apply target-model RoPE to mapped keys at the target positions. Inject mapped keys and values into the frozen small model.
5. Train a bounded residual on top of the fixed ridge map. For 70B → 8B, the selected residual mixes source-teacher KL with a native-8B stability anchor. For 8B → 1B, the selected low-rank residual optimizes task labels while preserving the fixed mapper contract.
6. Generate every new token with the small model. Mapping runs once at the prefix handoff, not once per decoded token.

## Frozen artifacts

### 70B → 8B

- Mapper: `/home/ubuntu/ultravox_campaign/overnight-audio-20260831/selected-nf4-mapper.safetensors`
- Mapper SHA-256: `5686dfff0435e406e10b813dd38282aba5217235c5f44ef0abd0a4d66ca30b30`
- Residual: `/home/ubuntu/ultravox_campaign/overnight-audio-20260831/70b-8b-kl-anchor020-scale015/checkpoint.pt`
- Residual SHA-256: `472f1b3bb2ba85f6792198cdda57b73c0ba46b654712274ca6872a320b007ef4`

### 8B → 1B

- Mapper: `/home/ubuntu/ultravox_campaign/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors`
- Mapper SHA-256: `a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa`
- Residual: `/home/ubuntu/ultravox_campaign/overnight-audio-20260831/8b-1b-residual-r8/best.pt`
- Residual SHA-256: `a4682898d0bb08b2e89cbed7619be5791e8acc6913e860b521914feca0adf881`

## Prospective acceptance

The candidates, model revisions, mapper/residual hashes, scorer, and latency runner are frozen in promotion lock SHA-256 `6313c944b47ebe4c1a3dd5fa489d54f498b35d9db7c798f6af6d4718f8f3fb37`.

The acceptance path evaluates a deterministic 192-row sample, 64 each from VoiceBench MMSU, BBH, and IFEval, then runs the pinned official VoiceBench scorer. Latency is measured separately on non-prospective audio at 16, 64, 128, and 256 generated tokens with 3 warmups and 12 measured repetitions.

The locked 70B → 8B candidate completed the real evaluator and pinned official VoiceBench scorer:

| Arm | MMSU | BBH | IFEval strict-prompt | Equal-subset macro |
| --- | ---: | ---: | ---: | ---: |
| Native 8B | 36/64 (56.25%) | 30/64 (46.88%) | 40/64 (62.50%) | **55.21%** |
| 70B → 8B transfer | **40/64 (62.50%)** | 24/64 (37.50%) | 10/64 (15.63%) | **38.54%** |
| Native 70B | 39/64 (60.94%) | 41/64 (64.06%) | 44/64 (68.75%) | **64.58%** |

The transfer's macro delta versus native 8B is **−16.67 percentage points**, with a paired bootstrap 95% interval of **[−25.52, −7.81]**. This is concrete evidence against promotion despite the +6.25-point MMSU result. The official IFEval aggregate tells the same story: transfer 0.2217, native 8B 0.7019, native 70B 0.7412.

- Prospective manifest SHA-256: `6a99727c38359b0186c888ad5cef28a7eba58f74c5c645f35f72b91cec72bc2e`
- Final 192-row result SHA-256: `b131eff4d62010180358cde9dc52a6f98b991731be06d936c5dcd87c7ab5464e`
- Official score SHA-256: `ff5973f3bba932a6be5e479c7b92a623a67cf3433c0da8ff95a3ae66d42ab240`

Execution caveat: the first process completed MMSU, then failed closed because BBH audio was 48 kHz while Whisper requires 16 kHz. The resumed evaluator used pinned high-quality `soxr_hq` resampling and an exact hash-verified 64-row prefix (`61785b9c...ac0`). The final 192-row output hash is stable, but strict single-process one-shot purity was therefore lost and `partial_resume.used=true` is recorded.

The 8B → 1B prospective arm and new multi-length latency measurements were not completed because unrelated jobs reclaimed the two H100s. They remain development-only claims.

## Limitations

- The historical 71-row OpenBookQA result is strong but no longer untouched.
- Development selection reused 64 OpenBookQA examples across multiple bounded experiments, so winner's-curse risk remains.
- The 70B → 8B historical co-resident path retained 93.46% rather than the original 95% native-8B decode-throughput gate.
- The selected 8B → 1B candidate materially improves native/direct-1B quality but remains below native 8B on development data.
- The 192-row VoiceBench sample is prospective confirmation, not a substitute for the full registered MMSU, BBH, IFEval, Commoneval, WildVoice, and ASR evaluation.
- The prospective 70B → 8B candidate failed macro acceptance and must not be described as generally better than native 8B.

## Next experiments

1. Diagnose the BBH and especially IFEval regressions before any further systems optimization or promotion attempt; broaden training beyond OpenBookQA and add instruction-following audio objectives.
2. For 8B → 1B, train against broader conversational and instruction-following audio rather than OpenBookQA-only labels. Use full-vocabulary loss and an explicit invalid-output guard.
3. Measure quality and p50/p90 latency across audio-duration and prefix-length quantiles, not a single audio sample.
4. Evaluate Commoneval, WildVoice, and LibriSpeech test-other before production claims.
