# Experiments A–C: Current Conclusions and Missing Evidence

**Date:** 16 September 2026  
**Question:** Is cross-model KV-cache transfer likely to create a commercially meaningful inference advantage?

![ABC evidence dashboard](abc-evidence-dashboard.svg)

## Bottom line

| Experiment | Current answer | Confidence |
|---|---|---|
| **A. Quality vs correction cost** | For independently trained Qwen pairs, current evidence looks closer to the **expensive-recompute curve** than the cheap-channel curve. No cheap correction has restored native trajectories. Behavioral cache distillation in Ultravox is the important positive counterexample. | Medium-high |
| **B. Scaling with context** | **Unanswered.** We have strong 8K TTFT points but no matched 4K→128K end-to-end sweep. We cannot claim the commercial long-context crossover yet. | High confidence that evidence is missing |
| **C. Customer utility per cost** | **Positive for a narrow audio product metric; unmeasured for text coding/RAG/provider workloads.** Ultravox 70B→8B improves quality-adjusted tasks/second and accuracy/$ versus native 70B, but not accuracy/$ versus native 8B. | Medium-high |

## Experiment A: quality-vs-correction-cost frontier

### What has actually been tested

#### Strongest independent Qwen small→large path: 8B→32B

- Zero/near-zero correction gives a reproducible provisional TTFT win.
- Direct mapped output is not native 32B: **0/3 exact** at the fundamental 8K point.
- A 256-token suffix repair remains **0/8 exact** on four held-out 8K prompts.
- Repair widths from **1 through 4096 tokens** remained **0/2 exact** in the one-prompt sweep.
- Native 8B itself shared longer prefixes with native 32B than the mapped verifier did.

This means the current 8B→32B exact-behavior curve is flat near zero over every partial-token repair tested. Recomputing recent tokens does not repair erroneous distant-prefix KV because future target queries continue attending to it.

#### Cross-scale hidden-anchor evidence: 1.7B→4B

| Target layers recomputed | Exact-hidden oracle KL-gap recovery |
|---:|---:|
| 12/36, 33.3% | 49.2% |
| 18/36, 50.0% | 69.8% |
| 24/36, 66.7% | **89.1%** |

The first passing oracle requires recomputing two-thirds of the target layers. The learned bridge fails even there: approximately 0.99 hidden-state cosine, but −159% KL-gap recovery and 47.9% top-1.

#### Selective-layer evidence

- The best single-layer oracle splice recovered at most **24.5%** of the KL gap.
- **24 of 36 layers** had to be replaced for 80% recovery.
- V corrections were more valuable than K corrections, but not sufficient alone.

#### Task-quality repair proxy: 4B→32B

| Mean repaired prompt tokens | Repair fraction | Accuracy | Fraction of native-32B accuracy |
|---:|---:|---:|---:|
| 7.6 | 25% | 62.5% | 83.3% |
| 15.8 | 50% | 69.5% | 92.7% |
| 23.7 | 75% | 71.9% | 95.8% |
| 28.4 | 90% | 74.2% | 98.9% |

This curve reaches target-like multiple-choice accuracy only after repairing most of the short prompt. It is a task proxy, not native trajectory recovery, and therefore cannot overturn the exactness/KL evidence.

#### Positive counterexample: behavioral cache adapters

Ultravox 8B→1B demonstrates a cheap missing-information channel **can exist when trained for behavior and domain**:

- Conversational mapper + rank-64 sequence-distillation residual matched native-1B free-form quality, 4.11 vs 4.11.
- It reached **37.5% vs 17.2%** native-1B accuracy on fresh sealed MMSU, p=0.012.
- Decode remained approximately **136 tok/s**.

This does not preserve native-8B behavior, but it proves compact cache correction can improve customer-relevant behavior at small-model decode speed.

### Conclusion for A

For independent Qwen 8B→32B, the evidence currently favors the second, unfavorable curve: substantial target computation is needed, and tested compact/post-hoc corrections do not restore native trajectories. The best lead is not another ridge sweep. It is to port the **Ultravox behavioral-distillation recipe** to Qwen: receiver-conditioned residual or source adapter trained through native-32B KL/rollouts, with transmitted bytes and target FLOPs measured explicitly.

## Experiment B: scaling with context length

### Evidence we have

At 8K context:

- Direct Qwen3-8B→32B mapped verifier: **2.52× TTFT**, but **0.883× total speed** and 0/3 native exactness.
- Held-out 8B→32B with 256-token repair: **2.089× median TTFT**, but **0.851× geometric-mean total speed** and 0/8 exactness.
- A separate approximate Qwen3-4B→32B B2 system: **2.636× geometric-mean TTFT speedup** and **1.177× total speedup**, CI [1.045, 1.325], but 0/8 native exactness.

### Evidence we do not have

There is no matched, all-inclusive 4K/8K/16K/32K/64K/128K sweep for one frozen KV-transfer system. Existing services are capped below the requested sweep or are carrying live workloads. The available H100 hosts were inspected and all had resident inference services or nearly full model allocations, so no disruptive benchmark was launched.

### Conclusion for B

The commercial long-context thesis is plausible but **not established**. The 8K TTFT gain says prefill avoidance scales in the right direction, while total latency says correction/verification still dominates. This is the highest-priority missing experiment because one clean curve could change the commercial conclusion.

### Required frozen run

For each context length 4K, 8K, 16K, 32K, 64K, 128K:

1. Native 32B target.
2. Frozen direct 8B→32B transfer.
3. Best behaviorally corrected transfer.
4. Conventional exact speculative baseline.
5. Three or more prompts × three repetitions, fixed 64- and 256-token outputs.
6. Include source prefill, transfer, mapping, correction, verification, decode, both GPUs, VRAM, and bytes.
7. Report exactness/quality beside total speedup. Never plot a fast approximate point as native-target inference.

**Promotion criterion:** lower 95% prompt-bootstrap bound above 1.0 at a commercially relevant context, with the quality contract met.

## Experiment C: customer metric, not model metric

### Existing customer-shaped result: Ultravox 70B→8B

VoiceBench OpenBookQA audio plus 128-token response:

| Arm | Accuracy | Wall time | Accuracy-weighted completions/s | Estimated cost / 1M requests |
|---|---:|---:|---:|---:|
| Native 8B | 69.0% | 2.035 s | 0.339 | $2,369 |
| KV transfer 70B→8B | **81.7%** | 2.380 s | **0.343** | $5,540 |
| Native 70B | 90.1% | 8.853 s | 0.102 | $20,607 |

Relative conclusions:

- Transfer vs native 70B: **3.37× better accuracy-weighted completions/s** and **3.37× better accuracy/$**.
- Transfer vs native 8B: **1.01× accuracy-weighted completions/s**, but only **0.51× accuracy/$** because it reserves two H100s.
- Therefore it is a strong substitute for native 70B, not a cost win over native 8B.

### Existing high-throughput result: Ultravox 8B→1B

- Fresh sealed MMSU: 37.5% transfer vs 17.2% native 1B and 43.8% native 8B.
- Free-form judge: 4.11 transfer vs 4.11 native 1B and 4.57 native 8B.
- Decode: approximately 136 tok/s, roughly 2× native-8B decode speed.
- Post-warmup handoff: roughly 70–100 ms in deployment-shaped tests.

This is promising for **task completion/second**, but the repository does not yet contain a matched full-distribution cost/QPS study across request lengths and concurrency.

### Text workloads remain unmeasured

The 4B→32B B2 campaign reports 96/128 mapped task accuracy versus 95/128 native-32B and a separate long-context speedup of 1.177×. Those datasets are explicitly separate and may not be pooled into accuracy/GPU-second. We therefore do not yet have SWE success/GPU-sec, RAG accuracy/$, or SLA-compliant QPS/GPU for the text system.

### Conclusion for C

Customer utility validates KV transfer in one narrow regime: **audio quality near a large model at much better latency/cost than the large model**. It does not yet validate a general inference-provider product. The next text experiment should be one real workflow, preferably long-context RAG accuracy/$ or SLA-compliant QPS/GPU, rather than another cache-cosine benchmark.

## Final decision

1. **A says:** no cheap native-equivalence channel has been found for independent Qwen pairs, but Ultravox proves behavioral adapters are a credible route.
2. **B says:** the decisive long-context crossover curve is missing and should be run next on a clean 2×H100 allocation.
3. **C says:** customer value is already positive versus native 70B in audio, but text-provider economics are unproven.

The project should proceed, but the next GPU spend should be concentrated on two experiments only:

- the matched 4K→128K context sweep, and
- a receiver-conditioned behavioral residual for 8B→32B evaluated on native-target KL/rollouts and a real long-context task.

Broad reconstruction sweeps are no longer the highest-value work.

## Evidence sources

- `results/kv-transfer-speculative-20260830/small-to-large/summary.json`
- `results/kv-transfer-speculative-20260830/high-tps-b2/final-report/summary.json`
- `results/kv-transfer-speculative-20260830/high-tps-b2/followups/4b-quality-repair/summary.json`
- `results/kv-transfer/qwen3-4b-residual-feature-ablation-20260816T232710Z/analysis.rechecked.json`
- `results/kv-transfer-speculative-20260830/mapping-recovery/shared-trunk-summary.json`
- `results/kv-transfer/qwen3-4b-ridge-rollout-residual-posthoc-latency-20260816T015833Z/public-verdict.json`
- `results/ultravox-70b-to-8b-audio-20260830/CO_RESIDENT_NF4_RESULTS.md`
- `results/ultravox-8b-to-1b-audio-20260830/HIGH_TPS_CAMPAIGN_20260903.md`
- `cross-model-kv-cache-transfer-experiment-synthesis-roadmap.md`
