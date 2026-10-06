# Past cross-model KV-cache translation: accuracy and latency

This inventory uses existing local result artifacts; no new model evaluation was run. It covers the completed text and audio translation campaigns located in the repository and retains negative results. It consolidates representative frozen candidates and selected development probes, rather than every training checkpoint or ablation.

The CSV/JSON stores one row per arm, benchmark, checkpoint family, and context length, with source paths, timing scope, and limitations. Blank timing means no associated measurement was found; it is not zero latency. Source file hashes are retained in the JSON. Run `python3 kv_translation_audit.py` from this directory to rebuild the inventory and figure.

- [Comparison figure](kv-translation-quality-latency.png)
- [Inventory CSV](kv-translation-inventory.csv)
- [Inventory JSON and source hashes](kv-translation-inventory.json)

## Public benchmark results with usable timing

**VoiceBench OpenBookQA, Ultravox 70B NF4 → Ultravox 8B BF16.** Quality on 71 questions: translated 58/71 (81.69%), native 8B 49/71 (69.01%), native 70B 64/71 (90.14%). Median audio-plus-128-token time: translated 2.380 s, native 8B2.035 s, native 70B8.853 s. Median TTFT: 229.9 ms, 44.2 ms, 169.6 ms respectively; decode59.64, 63.82, 14.63 tokens/s. **Timing is one separate audio sample, five repetitions after one warmup**, not a latency estimate across all 71 questions. Transfer improves accuracy over native 8B but costs additional startup and total time versus 8B; total generation is much faster than70B on this timing sample. These historical holdout rows were subsequently reused, so they are not fresh prospective evidence. Source: `results/ultravox-70b-to-8b-audio-20260830/co_resident_summary.json` and `CO_RESIDENT_NF4_RESULTS.md`.

**VoiceBench OpenBookQA, Ultravox 8B → Ultravox 1B, original rank 32 residual.** Transfer 36/71 (50.70%), native 1B 26/71 (36.62%), mapper-only 19/71 (26.76%), native 8B 49/71 (69.01%). Transfer natural decode134.9 tokens/s; fixed128 generation144.4 tokens/s. Native~145/~64 tokens/s are approximate reference speeds, not established paired timing across the 71-case cohort. No matched TTFT is supplied. The subsequent 64-case MMSU confirmation failed: transfer 25.0% versus native 1B29.69%.

**VoiceBench MMSU, Ultravox 8B → Ultravox 1B, mixed-r16.** On64 fresh sealed questions, transfer 20/64 (31.25%), native 1B 11/64 (17.19%), mapper-only 13/64 (20.31%), native 8B 34/64 (53.13%). Transfer natural decode was **133.0 tokens/s on this run**. The commonly repeated141.8/142 tokens/s came from a separate OpenBookQA rerun; it must not be assigned to this MMSU point. No matched native speed or end-to-end TTFT is reported for this 64-case run. These numbers are verified against the saved campaign report; the remote raw timing files were not independently recomputed locally. Source for these 1B results: `results/ultravox-8b-to-1b-audio-20260830/HIGH_TPS_CAMPAIGN_20260903.md`.

**QASPER validation, Qwen 3-8B → Qwen 3-32B, V4.** Same 32 questions, paper contexts1, 198–9, 040 tokens: mapped 23.57 AnswerF1, native 32B42.57 F1, native 8B42.01 F1. Median measured first-token times: mapped 262.3 ms, native 32B577.1 ms, native 8B176.7 ms. Median full-answer times: 560.9 ms, 1, 958.7 ms, 495.8 ms. All completed with EOS, no truncation. **The report explicitly calls the shared-host sequential stage timings descriptive and disallows comparative speed claims.** Quality clearly regressed, and native 32B failed the required 5-point headroom over 8B. F1 is not exact-answer accuracy. Source: `results/onetriangle-qwen-generalization-20261004/qasper-report.json` and `QASPER-RESULTS.md`.

## Synthetic tests with quality and timing on the same cases

**Qwen 3-8B → Qwen 3-32B, V4 operational-document QA.** Recomputed from the 512 quality rows themselves: mapped 498/512 (97.27%) at 145.49 ms median full TTFT, native 32B 495/512 (96.68%) at 248.02 ms, native 8B 422/512 (82.42%) at 87.77 ms. These128 documents have636–2, 306 tokens, with four questions each. Exact answers require EOS. The translator is task-trained; the tiny lead over 32B does not establish general superiority, and no task-fine-tuned8B comparison was run. Source: `results/onetriangle-qwen-studio-20261003/benchmark-v4/benchmark-rows.jsonl`.

The separate 8.3K scaling probe was only four documents × three repetitions with identifier questions: mapped/native both 12/12, 504.7/1, 306.9 ms. It must not be combined with the 512-question 97.27% score as though those questions ran at 8K.

**Llama3.1 8B → Qwen 3-14B, sparse box-color recall.** At8K: translated 61/64 (95.31%) versus native 64/64 (100%); median complete first-logit time411.65 ms versus 517.60 ms. The frozen quality/control gates passed. All1K/2K/4K/8K results and dense baselines are in the inventory. Source: `results/cross-family-sparse-20261002/RESULTS.md`.

**Llama3.1 8B → Qwen 3-32B, sparse box-color recall.** At8K: translated 61/64 (95.31%) versus native 64/64 (100%); first-logit471.05 ms versus 1, 216.53 ms. At2K transfer 59/64 and4K 60/64 failed the overall allowed-quality-gap criterion. The same 64 fact sets are reused across lengths, with three paired timing repetitions. Native and transfer use identical receiver placement across two GPUs. Source: `results/cross-family-sparse-scale32-20261002/RESULTS.md`.

**Llama3.1 8B → Qwen2.5 72B, record-order development candidate.** At8K: translated 60/64 (93.75%) versus native 64/64 (100%); first-logit517.23 ms versus 2, 180.14 ms. Rejected development candidate; final set unused. These64 questions share only eight fact sets, and the development set was reused for selection. At1K/2K native is 63/64, not 64/64. Native uses three H100 s; transfer uses four. Source: `results/cross-family-scale72-20261003/RESULTS.md`.

First-logit timing includes source prefill and translated-cache construction but is not total-answer latency. These measurements do not establish equal-total-GPU throughput or production-server latency.

## Additional outcomes and missing timing

- **Later prospective Ultravox 70B → 8B:**64 questions each from MMSU, BBH, IFEval; mapped 62.5%, 37.5%, 15.63% versus native 8B56.25%, 46.88%, 62.5%. Macro38.54% versus 55.21%; promotion failed. New timing was incomplete, so historical OpenBookQA latency is not assigned to these results. Source: `results/ultravox-audio-optimization-20260831/FINAL_RESULTS.md`.
- **Later convmap-r64 Ultravox 8B → 1B:** fresh MMSU 24/64 (37.5%) versus 1B 11/64 (17.19%) and8B 28/64 (43.75%). No MMSU-specific speed found. The136.3 tokens/s belongs to a separate 28-prompt spokenAlpacaEval run, with judge means4.11/5 transfer, 4.11/5 native 1B, 4.57/5 native 8B. The earlier mixed-r16 AlpacaEval48 had only 2.60/5 versus native 1B3.94/5 despite137.4 tokens/s. Both are retained in the CSV; judge scores are not accuracy.
- **Qwen 3-32B → 8B:** HellaSwag62.1% versus native 8B72.6%; PIQA76.3% versus 78.3%. No matched task timing. A separate 4, 095-token retrieval systems prompt had mapped 0% versus native 8B100% needle success; 640.72 ms versus 173.17 ms TTFT, 47.58 versus 47.93 decodeTPS. One prompt and three measured repeats cannot stand in for HellaSwag/PIQA latency. Source: `results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/three-arm-summary.md`.
- **Qwen 3-0.6B → 1.7B:**500 HellaSwag+500 PIQA cases in the k4/lambda sweep; baseline54.6%/70.2%, lambda 10 variant53.2%/69.8%. Latency was skipped. Source: `results/kv_transfer_k4_lambda10_analysis.md`. The local CPU checkpoint timing is diagnostic, not serving latency.
- **Early Qwen 3-8B → 32B WikiText:** real text, but quality is next-token agreement (41.7% direct, 27.6% ridge, 28.1% ridge+NN), not task accuracy. Its8K timing sweep (361.8/429.6/472.5 ms versus native 1, 235.5 ms) is a separate fixed-length microbenchmark. Source: `results/qwen3-8b-to-32b-20260819T030800Z/report/RESULTS.md`.
- **Minitron, Qwen sibling and four-model Qwen/OLMo→Granite/Phi campaigns:** located artifacts contain task scores without matching serving latency, or agreement/KL/NLL plus training/job timing. No additional verified matched accuracy/latency point was found for the main figure.

## Excluded from cross-model translation claims

The strong Llama 8B → 70B HELMET/LongBench results use source-guided raw-text selection followed by native target prefill, with the learned mapper disabled. They are not cache translation results. Same-model DeepSeek/LMCache transfer, DFlash/speculation-only speedups, and source-attention context pruning likewise do not answer this request. Earlier charts in this folder are preserved; `kv-translation-quality-latency.png` is the figure restricted to actual model-to-model KV translation.
