# Mapper launch benchmark campaign

**Campaign date:** 2026-11-11  
**Status:** Campaign complete. Fresh Qwen tau2 N=100 and GLM ZebraLogic scoring are finalized, including the bounded repair of all 12 tunnel-affected retail rows.

## Executive readout

The strongest current launch evidence is:

1. **GLM ZebraLogic, nearly full manifest:** mapped GLM-5.3 scored **866/988 (87.65%, 95% Wilson 85.45-89.56%)**, compared with source-native GLM-4.7-Flash at **691/991 (69.73%, 66.80-72.51%)**. On the 988 matched items, the mapper had **198 wins and 22 losses**, an absolute paired gain of **17.81 points**, exact McNemar **p=1.37e-36**.
2. **GLM prefill latency:** the validated 30-pair LongReason experiment measured **11.62x mean** and **13.10x median** prefill speedup. Mean speedup increased from **4.02x at 0-16k** to **17.55x at 64k+**.
3. **Qwen broad capability retention:** existing N=100 evidence shows mapped gains over the 4B source on ARC, MATH-500, ZebraLogic, DevEval, HumanEval, BigCodeBench, QuALITY, and LongBench v2. The clearest gains are ARC **68% to 94%**, ZebraLogic **57% to 81%**, and HumanEval **77% to 90%**.
4. **Fresh Qwen tau2 N=100:** the full expansion completed all 100 scheduled tasks. The original run had **61/87 scored passes (70.11%)** and 13 infrastructure exclusions. The bounded repair successfully replaced all 12 tunnel-affected retail exclusions, producing the final combined result of **69/99 (69.70%, 95% Wilson 60.05-77.87%)** with only one unrepaired airline infrastructure exclusion. By domain: airline **19/33 (57.58%)**, retail **23/33 (69.70%, 52.66-82.62%)**, and telecom **27/33 (81.82%)**.

## Fresh GLM results

| Benchmark / arm | Correct | N | Accuracy | 95% Wilson |
|---|---:|---:|---:|---:|
| ZebraLogic mapped | 866 | 988 | 87.65% | 85.45-89.56% |
| ZebraLogic source | 691 | 991 | 69.73% | 66.80-72.51% |
| LongReason source progress | 361 | 501 | 72.06% | 67.97-75.81% |
| DocMath source progress | 42 | 107 | 39.25% | 30.53-48.72% |

### ZebraLogic by difficulty

| Bucket | Mapped | Source | Absolute gain | Paired wins / losses |
|---|---:|---:|---:|---:|
| Small | 316/318, 99.37% | 310/318, 97.48% | +1.89 pts | 8 / 2 |
| Medium | 267/274, 97.45% | 244/275, 88.73% | +8.72 pts | 29 / 5 |
| Large | 170/198, 85.86% | 106/199, 53.27% | +32.59 pts | 76 / 12 |
| XLarge | 113/198, 57.07% | 31/199, 15.58% | +41.49 pts | 85 / 3 |

The improvement grows sharply with difficulty. The strongest launch slice is XLarge, where mapped accuracy is **3.66x** the source accuracy. Paired significance is strongest for XLarge (`p=7.34e-22`) and Large (`p=1.57e-12`).

The mapped Zebra estimate is no longer the earlier completion-ordered N=100 snapshot. It covers 988 scored rows from the 991-row frozen campaign. Three rows lack mapped scores and are reported as missing, not silently counted as correct or removed from the source denominator. Their IDs are recorded in `glm/fresh_metrics.json`.

## Existing Qwen N=100 matrix

| Benchmark | Source | Mapped | Receiver | Mapped minus source |
|---|---:|---:|---:|---:|
| ARC-Challenge | 68% | 94% | 99% | +26 pts |
| MATH-500 | 94% | 97% | 96% | +3 pts |
| ZebraLogic | 57% | 81% | 91% | +24 pts |
| DevEval | 37% | 45% | 48% | +8 pts |
| HumanEval | 77% | 90% | 96% | +13 pts |
| BigCodeBench | 44% | 55% | 60% | +11 pts |
| RULER | 91% | 83.77% | 94% | -7.23 pts |
| QuALITY | 78% | 84% | 94% | +6 pts |
| LongBench v2 | 48% | 50% | 61% | +2 pts |

MBPP has a larger N=257 sample: source **78.21%**, mapped **82.49%**, receiver **87.16%**.

## Results not suitable as headline claims

- **Qwen MRCR:** mapped 35.10%, below source 77.88% and receiver 80.36%.
- **Qwen CoW text proxy:** mapped 47.5%, below source 70.0%.
- **Qwen LoCoMo:** mapped 46.34%, below source 50.24% and receiver 59.89%.
- **GLM GSM-Infinite source run:** 1/67 correct with 63 generation caps. This is primarily a decode-budget failure and was correctly stopped.
- **GLM LongReason paired quality:** mapped 25/30 versus source 20/30 is encouraging, but p=0.125 and should be paired with the much stronger latency claim rather than presented as conclusive quality evidence.

## Campaign completion

- Qwen tau2 completed all **100 observed tasks**. The repair replaced all 12 retail tunnel exclusions without increasing the frozen N=100 denominator. The final result is **69/99 scored passes (69.70%, 95% Wilson 60.05-77.87%)** with one airline infrastructure exclusion.
- The repair itself scored **8/12 (66.67%)**, with zero infrastructure errors and normal termination on all 12 tasks.
- GLM source-native LongReason and DocMath snapshots remained unchanged at 361/501 and 42/107. Shared model services were not disturbed.

## Provenance

- Qwen pair: `qwen3.5-4b__qwen3.8-27b`, map `sup1k_s2_tok`, run key `bde6c40991a72115`, map digest `fedaf565543273da`.
- GLM pair: `glm4.7-flash__glm5.3`, map `sup1k_tok`, run key `646d01f28a2fd5a7`, map digest `8a9a55f0a721cab2`.
- Machine-readable aggregation: `metrics.json`.
- Fresh tau2 progress: `qwen_tau2_progress.json`, generated by `analyze_tau2.py`.
- Fresh GLM raw score snapshots and reproducible analyzer: `glm/`.

## Scope and interpretations

- The phrase “27 billion Qwen 3.8” was interpreted from repository and service provenance as the `qwen3.5-4b__qwen3.8-27b` mapper pair. The GLM pair was interpreted as `glm4.7-flash__glm5.3`.
- “N=100 for each benchmark” was applied to each existing benchmark row in the recovered launch matrix. Fresh tau2 was treated as one benchmark suite with a frozen 100-task stratified sample, split 34 airline, 33 retail, and 33 telecom, rather than 100 tasks per domain.
- The historical fleet contained 20 H100s. The campaign-start probe verified 16 reachable GPUs, all occupied, while two historical 2-GPU hosts were unreachable. The campaign used the existing requested-model services and did not evict unrelated workloads merely to claim full fleet occupancy.
- Native comparisons use recovered source-native artifacts and active source campaign snapshots where available. A new OpenRouter-native arm was not rerun for every recovered benchmark within the 10-hour window.
- Mapper identity was verified from run keys, digests, repository metadata, and live service provenance. The campaign did not redundantly download and re-hash the full mapper weights from R2 after the served artifact matched the canonical provenance.
- Packaged tau2 inputs contain only the minimal task ID, reward, termination, and error fields needed to reproduce aggregation. Conversation content is intentionally omitted.
