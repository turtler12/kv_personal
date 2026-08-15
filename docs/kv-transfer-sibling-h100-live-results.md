# Qwen3-4B sibling KV-transfer H100 campaign

## Final status

**Verdict:** strict trajectory **NO-GO in both directions**. The secondary judged-quality track is direction-dependent and confirms that perceived response quality is not the same objective as target-trajectory fidelity.

**Completed:** 2026-08-15 UTC
**Hardware:** 2 NVIDIA H100 80GB GPUs
**Frozen protocol:** `configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json`
**Retained evidence:** `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/summary.json`

Latency was not run because neither direction passed the predeclared strict gate.

## 1. Fundamental isolation

The earlier real-model experiments changed width and depth. This campaign removes those confounds by transferring caches bidirectionally between Qwen3-4B Instruct-2507 and Thinking-2507.

The checkpoints have the same 36-layer, 2,560-wide decoder, 32 query heads, 8 KV heads, 128 head dimension, RoPE theta 5,000,000, 262,144-token context limit, vocabulary, and raw tokenizer artifacts. Their chat templates differ. The waiver applies only to already-rendered identical token IDs. A serving system must preserve canonical history tokens across a handoff.

| Arm | GPU | Source | Target |
|---|---:|---|---|
| Instruct to Thinking | 0 | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f` | `Qwen/Qwen3-4B-Thinking-2507@768f209d` |
| Thinking to Instruct | 1 | `Qwen/Qwen3-4B-Thinking-2507@768f209d` | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f` |

The primary evaluation used 100 fresh WikiText-103 validation chunks with zero hash overlap against 700 retained prior samples, 1,000 HellaSwag items, and 1,000 PIQA items. The forced replay used all 28 complete validation chunks left after the primary window. Each judged-quality arm made 200 blind comparisons.

## 2. What the representation geometry says

Fine-tune siblings are far more aligned than either cross-scale pair, but they are not cache-equivalent.

| Finding | Instruct to Thinking | Thinking to Instruct |
|---|---:|---:|
| Exact source layer ranked first | 36/36 | 36/36 |
| Exact-layer mean combined R² | 0.9100 | 0.9101 |
| Exact-layer key R² | 0.9118 | 0.9117 |
| Exact-layer value R² | 0.9083 | 0.9086 |
| Held-out NLL selected k | 8 | 8 |
| Forced-KL32 best raw k | 8 | 8 |
| Forced-KL32 one-SE k | 2 | 8 |

This changes two earlier beliefs:

1. **Depth warping is not needed for exact-architecture siblings.** The correct correspondence is the diagonal, layer for layer, in every target layer.
2. **The large key/value asymmetry is not universal.** In this sibling regime K and V have nearly identical linear predictability. The earlier V weakness does not carry into the exact-sibling regime. This run does not isolate which component of cross-scale change caused the earlier asymmetry.

The remaining approximately 9% linear residual is still behaviorally large. Increasing k improves forced KL modestly, but no static rank restores the target trajectory.

| Arm | k=1 KL32 | k=2 KL32 | k=4 KL32 | k=8 KL32 |
|---|---:|---:|---:|---:|
| Instruct to Thinking | 0.04916 | 0.04689 | 0.04566 | **0.04375** |
| Thinking to Instruct | 0.09525 | 0.10083 | 0.10022 | **0.08494** |

For Instruct to Thinking, k=2 is within one standard error of k=8. If this mapper is ever retained as an initialization, k=2 is the economical starting point rather than k=8.

## 3. Boundary metrics pass while trajectories fail

All four candidate paths look acceptable under the old one-token, perplexity, and task-retention view.

| Arm and path | Top-1, 95% CI | KL1 | PPL ratio | Floor-normalized task retention | Exact prefix mean / median | Survive 32 tokens |
|---|---:|---:|---:|---:|---:|---:|
| Instruct to Thinking, direct | 0.88 [0.81, 0.94] | 0.0853 | 1.012 | 1.004 | 7.36 / 5 | 3% |
| Instruct to Thinking, mapped | 0.91 [0.85, 0.96] | 0.0482 | 1.058 | 0.972 | 9.37 / 6 | 2% |
| Thinking to Instruct, direct | 0.90 [0.84, 0.96] | 0.0577 | 0.989 | 0.970 | 9.74 / 7 | 4% |
| Thinking to Instruct, mapped | 0.86 [0.79, 0.92] | 0.0630 | 1.053 | 0.961 | 8.45 / 7 | 2% |

Only one of 400 primary candidate rollouts matched the oracle for all 128 tokens. The exact-architecture sibling runs sustain roughly 7 to 10 exact tokens on average, compared with the historical cross-scale result of 2.45 tokens, but this comparison is across different checkpoint pairs. One-token metrics remain poor predictors of multistep stability.

Reinjection remained a clean control:

- Instruct to Thinking: top-1 0.99, KL 0.000428
- Thinking to Instruct: top-1 0.98, KL 0.000493

The adapter and cache execution path are therefore not the limiting factor.

## 4. The predeclared KL32 gate fails both directions

| Arm | Direct KL32, SE | Mapped k=8 KL32, SE | Rule | Result |
|---|---:|---:|---|---|
| Instruct to Thinking | 0.06701, 0.00574 | **0.04375, 0.00330** | Recover at least 80% of the direct-to-oracle gap | **FAIL**, 34.7% recovery |
| Thinking to Instruct | **0.04999, 0.00516** | 0.08494, 0.00930 | Direct mean is below the 0.05 guard, so mapped must remain at or below 0.05 | **FAIL** |

The directionality is the most actionable result:

- **Instruct to Thinking:** mapping helps. The paired KL32 change is -0.02326 with SE 0.00470. This is 34.7% gap recovery, still short of promotion.
- **Thinking to Instruct:** the direct mean falls only 0.000013 below the 0.05 guard and has SE 0.00516, so it is not robust evidence of near-zero equivalence. Mapping nevertheless worsens KL32 by a paired +0.03495 with SE 0.00674 and should be bypassed in this direction.

There is no symmetric static transfer method. Any router must select a transfer mechanism by ordered model pair, not merely by architecture family.

## 5. Judged response quality is a separate axis

A pinned Qwen3-4B judge compared each direct and mapped rollout to the target oracle. Order alternated deterministically. The judge saw context and continuation text, not variant identity. Wilson intervals are for candidate preference excluding ties. Quality-difference intervals are paired bootstraps.

| Arm and path | Wins versus oracle | Preference, 95% CI | Mean quality delta, 95% CI | Parse failures |
|---|---:|---:|---:|---:|
| Instruct to Thinking, direct | 60-35 | **0.632 [0.531, 0.722]** | **+0.737 [0.263, 1.211]** | 5/100 |
| Instruct to Thinking, mapped | 51-46, 2 ties | 0.526 [0.427, 0.622] | +0.121 [-0.323, 0.556] | 1/100 |
| Thinking to Instruct, direct | 34-63 | **0.351 [0.263, 0.450]** | **-0.629 [-1.031, -0.216]** | 3/100 |
| Thinking to Instruct, mapped | 55-44 | 0.556 [0.457, 0.650] | +0.202 [-0.212, 0.606] | 1/100 |

This is not evidence that direct Instruct to Thinking reproduces Thinking. It is evidence that an exact trajectory is not required for this judge to prefer the response. The opposite direct direction is significantly disfavored. Specialization style is directional, and a single base-model judge can itself have style preferences. This track should be repeated on real conversation handoffs with multiple judges or humans before any product claim.

## 6. What is exploitable now

### A. Use an ordered-pair policy

The best cache action differs by direction:

- Instruct to Thinking: a learned map improves fidelity over direct reuse.
- Thinking to Instruct: direct reuse is the better measured fidelity path on this slice, and the static map should be disabled.

A global rule such as “map all sibling caches” is contradicted by the measurements.

### B. Separate product quality from trajectory fidelity explicitly

The judged track and KL32 disagree in both directions. A TrustRouter handoff can therefore expose two modes:

- **trajectory-preserving mode:** require KL32 and rollout gates, currently NO-GO;
- **lossy response-quality mode:** evaluate task-specific conversation quality, with explicit disclosure that the target trajectory is not preserved.

Do not silently use judged preference as a replacement for the strict gate.

### C. Keep the diagonal and reduce capacity before adding complexity

Every exact layer is the top source layer. The next mapper should start from same-layer identity plus a small learned residual. For Instruct to Thinking, k=2 is within one SE of k=8 on KL32, so a smaller map is the right initialization for rollout-aware training.

### D. Train against the failure metric

Cache MSE produces R² near 0.91 but still fails KL32. The next controlled intervention should optimize oracle-forced multistep KL directly, first as a directional residual on the same-layer map. A useful kill rule remains a held-out KL32 gap-recovery gain of at least 0.15 over the ridge initialization.

### E. Do not spend on latency yet

The protocol correctly gated latency behind quality. Mapping-time optimization cannot rescue a method that fails its trajectory objective. If a lossy judged-quality product mode is pursued, latency must be measured as a separate new protocol with both sunk-source and non-sunk-source accounting.

## 7. Decision and next experiment

**Scientific decision:** exact dimensions remove much of the cross-scale damage, but fine-tune drift alone is sufficient to defeat static linear KV transfer. Static mapping is not promoted.

**Highest-value next experiment:** directional rollout-aware training on the exact-layer residual, with direct injection retained as an explicit baseline and bypass option. Train Instruct to Thinking first because the static map already produces positive KL32 recovery. Do not train the reverse map until it can beat the strong direct baseline.

For a product-quality branch, run the same three arms on actual mid-conversation Instruct-to-Thinking switches, use at least two heterogeneous judges plus a human audit subset, and predeclare a non-inferiority margin against full target prefill.

## 8. Provenance and verification

- Primary code commit: `69b170870d1c1df3e50409b72d0432293b0f626b`
- Resumable replay and judge commit: `e386d55`
- Strict KL32 gate and final launcher commit: `f7acebd5b3153325d11d298a28d922a1263b3854`
- Local validation: 178 real-transfer tests passed, Ruff passed, launcher syntax and protocol JSON passed
- Final result manifest: `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/SHA256SUMS`
- Machine-readable synthesis: `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/summary.json`

Operational amendments were frozen before their affected measurements: the primary data window moved before model measurement, forced replay used the 28 chunks actually available, the judge moved from an incomplete Apple snapshot to the pinned H100 snapshot before judging, and a dedicated direct-versus-mapped KL32 runner was added before strict-gate measurement. The first launch stopped before model measurement on an incorrect checkpoint context-length registry. The corrected campaign retained every completed stage and resumed without recomputing primary outputs.
