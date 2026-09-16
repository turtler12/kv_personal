# Complete KV-Cache Transfer Experiment Record

**Updated:** 16 September 2026  
**Goal:** transfer KV-cache state between different models so that inference becomes faster while preserving useful target behavior. This includes small→large prefill acceleration and large→small quality-at-fast-decode paths.

## Executive conclusion: we have multiple successful frontiers

The experiments are **not broadly unsuccessful**. They establish three concrete **cross-model KV-cache transfer** success frontiers:

| Priority | Successful frontier | Verified result | What succeeded | What to pursue next |
|---:|---|---|---|---|
| **1** | **Ultravox 8B → 1B cache transfer** | 37.5% vs 17.2% native-1B accuracy on fresh sealed MMSU, McNemar p=0.012; native-1B free-form quality matched at 4.11; ~136 tok/s | Behavioral distillation converted an 8B-prefilled cache into useful 1B state while retaining 1B-class decode speed | Generalize the conversational mapper/residual across domains, then measure full response-length crossover against native 8B |
| **2** | **Ultravox 70B → 8B cache transfer** | 81.7% accuracy, 90.6% of native-70B quality; 3.72× faster total response and 4.08× higher decode TPS than native 70B | Quantization-aware mapping produced a strong quality/latency point at near-8B decode speed | Accelerate or amortize the 70B prefill, now 78% of TTFT; preserve GPU-resident packed mapping |
| **3** | **Qwen3-8B → 32B small-to-large TTFT transfer** | 2.52× direct TTFT improvement; 2.089× held-out median TTFT improvement on every 8K prompt | Small-model prefill reliably replaces most provisional large-model prefill latency | Combine compact correction state, rollout-aware training, and native-target verification without losing the TTFT gain |

Two additional **non-transfer controls** prove that the surrounding serving stack can accelerate inference, but they are not counted as KV-transfer successes:

- Same-target DFlash achieved **3.202× paired-median speedup** with 12/12 canonical exactness, then **2.154× geometric mean** on a disjoint eager-vLLM confirmation with 12/12 exact runs.
- Conventional 8B→32B speculation preserved exact target output and achieved **1.235× median paired** and **1.207× geometric-mean speedup**.

The main unresolved target is narrower: we have not yet made **native-equivalent, independently trained Qwen3-8B→32B KV transfer** faster end to end. Its transferred state robustly wins TTFT but remains approximate, so correction and verification erase the total-latency gain. This failure boundary should guide the next experiments, not overshadow the successful audio-transfer and exact-hybrid results.

## What we should pursue now

1. **Primary research track: behavioral cache distillation.** The Ultravox 8B→1B result is the clearest evidence that training through target behavior works where cache MSE and cosine fail. Port the conversational mapper plus sequence-distillation residual to text-model pairs.
2. **Primary systems track: preserve the 8B→32B TTFT win.** Start from the repeatable 2.089× held-out TTFT result and add the smallest possible native-target correction mechanism. Track a latency budget for every correction byte and target call.
3. **Secondary product track: optimize successful large→small transfer.** For 70B→8B, source prefill is now the bottleneck; for 8B→1B, expand training-domain coverage and measure end-to-end crossovers by context and response length.
4. **Model co-design track: cache-compatible families.** The residual-PCA oracle says mapping capacity exists but independent-model source features do not predict the missing target state. Joint training should make that state recoverable by construction.
5. **Supporting systems track, not the core contribution: authoritative verification and DFlash.** Use these mechanisms only to make transferred caches safe and efficient. Do not present their standalone speculative-decoding gains as KV-transfer results.

## How to interpret the metrics

- **TTFT:** time to first token. A mapped verifier may win this metric while still producing a non-native model state.
- **Total speedup:** native total latency divided by candidate total latency. Above 1.0 is faster.
- **Native equality:** exact continuation equality with the native target under deterministic decoding.
- **Mapped-verifier acceptance:** agreement with an approximate mapped target state. This is not native-target acceptance.
- **Top-1 / KL32 / rollout prefix:** increasingly strict fidelity measures. One-step agreement can look acceptable while autoregressive rollouts fail immediately.
- **Retention:** downstream task accuracy retained relative to the target. This can remain high despite trajectory divergence.

## Experiment ledger

### 1. Toy perturbed-transformer experiments

**Question.** Can a linear map transfer caches when source and target representations differ only modestly?

**Result.** Mapping improved next-token top-1 from 79% to 98% at perturbation α=0.12. An affine-irreducible hidden residual of roughly 8%–12% remained. Exact-boundary target recomputation reached 100% top-1 across 480 cases and 10 seeds. At α=0.05 the mapped result reached 96.9%.

**Lesson.** Transfer is feasible under small representational drift. Exact target recomputation can remove accumulated error, motivating sibling-model and hidden-anchor experiments.

### 2. Qwen3-0.6B → Qwen3-1.7B linear transfer

**Question.** Does the toy result extend to real cross-scale models?

**Result.** Best result was rank k=1 with 61% next-token top-1 against an 80% gate. PPL ratio 1.14 and retention 0.851 passed, but trajectory fidelity failed. Direct injection reached 2%; exact reinjection reached 99%–100%, validating the execution path.

**Lesson.** Cache plumbing was correct. Coarse quality and PPL can pass while target trajectories fail.

### 3. Mapper-rank, precision, and regularization sweeps

**Arms.** k=1 through k=24, adaptive per-layer rank, FP32/FP64 ridge, and λ sweeps.

**Result.** Adaptive selection chose k=1 for every layer in the small-pair study. A forced k=4 FP32 λ=0.01 run was numerically invalid: seven V maps had negative R², worst R² −378,306, and ‖W‖ reached 1.75e7 with only 3.1 samples per feature. FP64 at the same λ restored fit stability and R²≈0.688, but top-1 remained around 0.60–0.62.

**Lesson.** Numerical conditioning mattered for valid measurement but did not solve transfer. Rank was not the main lever. Stable standardized FP64 ridge, scale-relative regularization, Cholesky/Woodbury solving, R² gates, and norm guards became mandatory.

### 4. Qwen3-1.7B → Qwen3-4B paper-scale transfer

**Question.** Does more data and a larger mapping rank recover target behavior?

**Result.** At k=24, top-1 was 0.650 with CI [0.56, 0.74], retention 0.9123, and PPL ratio 1.2384. Free rollouts shared only 2.45 of 128 tokens on average. More diverse calibration and better conditioning missed frozen promotion gates.

**Lesson.** Static linear mapping preserves task-level information but not native autoregressive state. One-token metrics are insufficient.

### 5. Causal layer and K/V replacement diagnostics

**Question.** Is failure localized to a small number of layers or one cache component?

**Result.** The best single-layer intervention recovered no more than 24.5% of the KL gap. Replacing 24 of 36 layers was required for 80% recovery. Values were harder to predict than keys and more causally important: a V oracle splice recovered 3.4× more than a K splice. Damage was diffuse, with notable failures near upper layers 29, 31, 32, and 33.

**Lesson.** A cheap repair of one or two layers is unlikely to work. Spend modeling or recomputation capacity on V and on distributed upper-layer errors.

### 6. Hidden-anchor plus target-suffix recomputation

**Question.** Is the residual-stream hidden state a better restart currency than KV alone?

**Result.** At boundary 12, the exact hidden-state oracle recovered 89.10% of the KL gap and reached 0.9375 next-token top-1. The learned static ridge bridge, despite approximately 0.990 held-out hidden cosine, produced −1.5939 KL-gap recovery, 0.4792 top-1, and only 0.8958 exact rollout-prefix tokens. Oracle feasibility declined at later boundaries: 0.8134 at layer 12, 0.6977 at 18, and 0.4924 at 24. The unoptimized measured speedup at boundary 12 was 0.165×; the layer-only theoretical ceiling was 1.5×.

**Lesson.** Hidden state is restartable in principle, but cosine/MSE is the wrong bridge objective. The viable lead is context-conditioned, rollout-aware bridge training, not another static ridge fit.

### 7. Qwen3-4B sibling-model controls

**Pair.** Qwen3-4B-Instruct-2507 ↔ Qwen3-4B-Thinking-2507.

**Purpose.** Test whether same geometry and closely related training make transfer easier.

**Result.** The campaign validated model revisions, hashes, mapper artifacts, and evaluation schemas. Long-context RULER evaluation was invalidated by a 93.2% truncation rate against a ≤1% gate, so it cannot support a quality claim. Sibling alignment did not produce a clean deployable win in the retained acceptance record.

**Lesson.** Same geometry is still attractive, but evaluation must avoid truncation and distinguish architectural compatibility from behavioral compatibility.

### 8. Rollout-aware residual and feature-ablation experiments

**Question.** Can a learned residual trained closer to behavioral loss repair static mapped caches?

**Result.** These experiments produced the best Qwen3-4B trajectory-KL variants and isolated useful feature groups, but did not establish native-equivalent generation plus end-to-end speedup. They reinforced that optimization target matters more than mapper rank and that held-out rollout metrics must gate promotion.

**Lesson.** Continue only with native-target, multistep objectives and held-out autoregressive evaluation.

### 9. Minitron/Llama four-way campaign

**Arms.** Native target, mapped cache, residual correction, and oracle/control paths across multiple seeds and checkpoints.

**Purpose.** Test whether a related compressed/model-family pair offers a better compatibility regime than independently trained Qwen scales.

**Result.** Extensive seeded training, validation, checkpoint, and reproduction artifacts were retained. No authoritative deployable speedup appears in the consolidated acceptance summary, so this campaign is supporting evidence rather than a headline win.

**Lesson.** Related-model provenance may help, but a paper claim must be based on the frozen confirmation aggregate, not the best checkpoint or validation screen.

### 10. Qwen3-30B / MoE / larger-model mapping studies

**Arms.** Legacy ridge, residual scaling, pure-KV MSE, sibling-like Qwen3-30B variants, and rank/LR sweeps.

**Result.** The experiments explored whether larger dimensions, MoE structure, or residual correction changed the mapping frontier. They did not produce a verified native-target end-to-end acceleration result. They helped identify regression-objective mismatch and the danger of selecting on reconstruction alone.

**Lesson.** Do not expand broad post-hoc mapper sweeps without a causal or behavioral reason.

### 11. Qwen3-32B → Qwen3-8B large-prefill/small-decode

**Question.** Can a large model prefill and transfer state downward to a cheap decoder?

**Quality result.** WikiText prefix NLL worsened from 2.116 native-8B to 3.329 mapped, with next-token KL 1.859 and top-1 agreement 0.484. HellaSwag accuracy fell 0.105 [−0.129, −0.082]; PIQA fell 0.020 [−0.040, 0.001].

**Systems result.** At 1023 tokens, mapped TTFT was 193.4 ms versus 59.3 ms native 8B; at 4095 tokens it was 640.7 ms versus 173.2 ms. The mapped path required both a 32B source and 8B target and transferred hundreds of MB.

**Lesson.** This direction is not the current acceleration lead. Source prefill is expensive and quality falls.

### 12. Direct Qwen3-8B → Qwen3-32B mapped verifier at 8K

**Question.** Can the small model prefill the full prompt, map its KV upward, and avoid native 32B prefill?

| Arm | TTFT | Total latency | TPS | Native equality |
|---|---:|---:|---:|---:|
| Native 32B | 1188.26 ms | 1763.55 ms | 9.07 | 3/3 |
| Ordinary exact custom speculation | 1254.20 ms | 2172.56 ms | 7.36 | 3/3 |
| Direct mapped verifier | **470.94 ms** | 1997.21 ms | 8.01 | 0/3 |
| Ridge mapped verifier | 603.48 ms | 2455.27 ms | 6.52 | 0/3 |

**Result.** Direct mapping achieved the clearest KV-transfer benefit: **2.52× lower TTFT**. It was nevertheless 13.3% slower in total than native and was not native-32B-equivalent. Ridge was worse than direct mapping.

**Lesson.** The prefill saving is real. The remaining problem is fidelity and decode/verification overhead, not whether small-model prefill can reduce provisional TTFT.

### 13. Partial target suffix repair

**Question.** Can the target recompute only the newest prompt tokens to repair mapped distant-prefix KV?

**Result.** A 256-token repair was best on one prompt: 582.6 ms TTFT, 1642.8 ms total, and 9.74 TPS versus approximately 1200 ms, 1783 ms, and 8.97 TPS natively. That was 2.06× TTFT and 1.085× total speedup on that prompt. Every repair width from 1 to 4096 remained 0/2 exact because later target queries still attended to incorrect distant-prefix KV.

**Lesson.** This is our strongest single-prompt KV-transfer latency lead, but it did not generalize or restore authority.

### 14. Held-out small-to-large validation

**Setup.** Four pinned non-overlapping 8192-token WikiText chunks, two repetitions, 32 generated tokens, 256-token suffix repair.

| Proposal width | Median TTFT speedup | Geometric-mean total speedup | Faster prompts | Native equality |
|---:|---:|---:|---:|---:|
| 1 | **2.089×** | 0.851× | 0/4 | 0/8 |
| 2 | 1.886× | 0.759× | 0/4 | 0/8 |
| 4 | 1.781× | 0.833× | 1/4 | 0/8 |
| 8 | 1.599× | 0.774× | 1/4 | 0/8 |

**Lesson.** TTFT replicated extremely consistently, 2.085×–2.093× per prompt. Total latency and fidelity did not. Native 8B itself shared longer prefixes with native 32B than the mapped verifier did.

### 15. Same-architecture Qwen3-32B-FP8 → 32B-BF16 transfer

**Question.** If geometry is identical, can high cache reconstruction yield native behavior?

**Offline result.** Direct transfer reached 0.9980 held-out V-cache cosine, with weakest layer 0.9959. Affine calibration slightly worsened it to 0.9972.

**Autoregressive result.** FP8 draft plus exact native-BF16 cache accepted 60/64 proposals, matched all 32 native positions, and was 2/2 exact. Injecting the calibrated FP8 cache into BF16 produced 96.88% agreement with its approximate mapped state but only 2/64 native positional matches and 0/2 exact outputs. Native BF16 total latency was 2372.4 ms versus roughly 6101 ms mapped in the installed eager FP8 path.

**Lesson.** Even 0.998 cache cosine does not establish a valid native state. Tensor reconstruction is not an adequate training or promotion objective.

### 16. Cross-scale high-fidelity reconstruction frontier

**Arms.** 8B→32B and 14B→32B ridge; source-layer selection; cross-head inputs; nonlinear low-rank maps; ridge-anchored residuals; K+V features; normalized hidden states; residual-PCA oracle.

**Result.** Best held-out V cosine was 0.6871 for 8B→32B and 0.7020 for 14B→32B. A residual-PCA oracle reached 0.9419 at rank 512 only when given true held-out error coefficients, showing sufficient output capacity but inadequate predictive source features.

**Lesson.** The missing target state is not recoverable from current source features by simple post-hoc mapping. This motivates jointly trained cache-compatible models or additional transmitted state.

### 17. Native partial-prefill upper bound

**Question.** How much target computation is needed before aggregate cache cosine crosses 0.90?

**Result.** The threshold was crossed only after computing 56 of 64 target layers exactly. The remaining eight mapped layers averaged only 0.383 cosine.

**Lesson.** Aggregate metrics can hide a weak mapped tail. Saving only eight layers is unlikely to justify transfer complexity.

### 18. Literal FP8-cache → 8B-draft → BF16-target speculation

**Question.** Can literal cache transfer be inserted into an exact speculative pipeline?

**Result.** The path ran end to end and could preserve exact output through revalidation, but took 1610.71 ms versus 584.54 ms native in the custom runtime.

**Lesson.** Functional integration is solved. Mapping, transfer, and verification overhead currently dominate.

### 19. High-throughput mapped speculation and scheduling

**Arms.** Serial verification, pending-token fusion, adaptive proposal growth, streak-based k=64, quality repair, confidence gating, and 4B confirmations.

**Results.** Serial mapped speculation accepted 5202/6978 proposals, rate 0.7455. Pending-token fusion was rejected at 0.785× geometric speed ratio and was not token-equivalent. Streak2-k64 showed a small one-run 1.0198× geometric speed ratio with CI [1.0045, 1.0358], but only 7/8 token arrays matched, so it remained a selection candidate. A 64-trajectory learned proposer raised weighted acceptance from 75.54% to 76.26%. Scaling to 256 trajectories improved held-out top-1 agreement from 0.7129 to 0.8060 and KL from 1.8208 to 0.7277, but end-to-end accepted 212/277 versus 210/278 and was 2.66% slower.

**Lesson.** Better offline agreement and a few more accepted tokens are not enough. Optimization must reduce verifier calls or mapped-state cost materially while preserving exactness.

### 20. Shared-trunk/contextual-exit recovery

**Question.** Can shared computation or a contextual exit generate better proposals than post-hoc KV regression?

**Result.** The best retained result was exact and above 90% proposal acceptance, and faster on 2/4 prompts, but slower in aggregate.

**Lesson.** This is a stronger architectural lead than independent-model ridge mapping. Kernel/runtime overhead is now as important as proposal quality.

### 21. Conventional speculative-decoding controls

**8B→32B.** vLLM 0.28.0, proposal length 2, four prompts: 4/4 exact native output, median paired speedup 1.235×, geometric mean 1.207×, summed-median speedup 1.182×, faster on 3/4 prompts. TTFT improved on 0/4 because this is primarily a decode win.

**14B→32B.** Exact on the tested prompt and 1.118× faster, 982.9 ms to 879.0 ms, at k=2. A custom-runtime run accepted 102/140 proposals.

**Lesson.** Exact inference acceleration is achievable on this hardware and target. KV transfer must outperform or complement this baseline, not merely beat an unoptimized custom implementation.

### 22. Position-band and long-context diagnostics

**Question.** Can recomputation focus on attention sinks and recent tokens rather than the entire sequence?

**Status.** Analytical planning projected a possible 8×–9× layer-work speedup at 8K if a narrow band sufficed, but this was not an observed result. Full exact-hidden suffix recomputation already failed the quality oracle at later boundaries, so a position-band implementation requires a causal upper-bound experiment first.

**Lesson.** Position-aware repair remains high-upside but unproven. It should be tested with shuffled/random-band negative controls and a frozen feasibility gate before engineering optimization.

### 23. DeepSeek-V4 / SSM-prefill exploratory work

**Purpose.** Explore whether architectures with alternative sequence-state mechanisms create a better prefill-transfer boundary.

**Status.** Latency, width-sweep, production-smoke, and full-transfer artifacts exist, but they have not been promoted into the authoritative KV-transfer headline. Treat them as exploratory until their quality, exactness, and total-latency gates are consolidated.

### 24. DFlash parallel drafting and KV-cache integration

**Same-target DFlash.** On four frozen Qwen3-8B prompts, block-16 DFlash achieved 3.202× paired-median and 2.984× geometric-mean speedup with 12/12 canonical exactness. A disjoint eager-vLLM confirmation achieved 2.136× paired median, 2.154× geometric mean, four of four prompt wins, and 12/12 exact runs. This is a strong exact parallel-drafting result, not cross-model KV transfer.

**Larger authoritative target.** Hierarchical DFlash used native 8B context features, parallel DFlash proposals, and Qwen3-32B-AWQ verification. Width 16 was 12/12 exact, with 1.172× paired median and 1.270× geometric mean. It established an exact AWQ hybrid frontier, but did not cleanly beat the matched conventional AWQ baseline at 1.251× median and 1.217× geometric mean.

**LMCache integration.** Stock vLLM DFlash+LMCache appeared to yield 2.356× geometric speedup and 2.163× TTFT speedup, but it cached 41 target-plus-draft layers and changed the long-prompt output. Target-only filtering still left draft state inconsistent and matched only 9/12. Those cache-hit speedups are invalid as quality-preserving claims.

**Adaptive scheduling.** Fine-grained shrinking collapsed to widths 2–4 and was rejected at 0.513× geometric speedup. A near-tie replay threshold of 0.05 preserved 4/4 exactness in a one-run screen and reached 1.199× geometric mean, but was selection-only evidence.

**Lesson.** Wide parallel drafting is real and fast, but DFlash state must be cached with method-specific semantics. Acceptance percentage alone is not the scheduler objective; target-call reduction, exact correction, and prompt heterogeneity determine latency.

### 25. Ultravox 70B → 8B audio KV transfer

**Method.** Ultravox 70B NF4 prefills audio on GPU 0; 64 selected source layers transfer in memory to GPU 1; a quantization-aware packed ridge mapper constructs BF16 8B KV; frozen 8B decodes.

**Sealed result.** On 71 untouched VoiceBench OpenBookQA samples, transfer scored 58/71 (81.7%), versus native 8B at 49/71 (69.0%) and native 70B at 64/71 (90.1%). For audio plus 128 tokens, transfer took 2.380 s versus 2.035 s native 8B and 8.853 s native 70B. It decoded at 59.64 tok/s, versus 63.82 for 8B and 14.63 for 70B. Co-resident optimization cut transfer TTFT from 339.9 to 229.9 ms, with 179.7 ms spent in 70B prefill and 22.9 ms in mapping.

**Verdict.** This is a successful quality/latency operating point: 3.72× faster than native 70B, 4.08× its decode TPS, and 90.6% of its accuracy. It is not faster than native 8B and costs 17.0% more total time than native 8B. Applying a BF16-trained mapper to NF4 collapsed development accuracy to 46.9%; quantization-aware refitting restored it to 87.5%. A centered packed kernel gave a 7.425× standalone mapping speedup.

**Lesson.** Quantization-aware fitting and GPU-resident co-location matter. Once transfer is optimized, source prefill dominates TTFT, so accelerating or amortizing the teacher is the next lever.

### 26. Ultravox 8B → 1B high-throughput audio transfer

**Method.** Frozen 8B listens once; normalized-depth ridge maps KV into 1B geometry; a small cache-space residual corrects it; frozen 1B decodes.

**Initial MC result.** On sealed OpenBookQA, mapped+residual reached 50.7% versus native 1B at 36.6%, decoding at 134.9–144.4 tok/s versus roughly 64 tok/s for native 8B. The first prospective MMSU confirmation failed, 25.0% versus native 1B at 29.7%, exposing domain overfit.

**Mixed-domain result.** A preregistered mixed-domain rank-16 residual reached 31.2% versus native 1B at 17.2% and native 8B at 53.1% on sealed MMSU, p=0.047, at 133 tok/s. It nearly doubled native-1B accuracy within the trained domain while retaining about 2× native-8B decode speed.

**Free-form boundary and fix.** The MC-trained residual failed conversation badly, judge mean 2.60 versus 3.94 native 1B. A conversational mapper plus rank-64 sequence-distillation residual then matched native-1B free-form quality at 4.11 with zero refusals, scored 37.5% versus 17.2% native 1B on a fresh sealed MMSU set (p=0.012), and decoded at 136.3 tok/s. The deployed public path was exercised through `/healthz` and `/v1/compare`, including malformed-input handling.

**Verdict.** This is the strongest demonstrated cross-model KV-transfer quality/throughput result in the repository. It improves a frozen 1B decoder using 8B-prefilled state at 1B-class decode speed. Its end-to-end latency advantage over native 8B depends on including the 8B prefill and one-time mapping/residual cost, so the full context-length and response-length crossover must remain explicit.

**Lesson.** Behavioral distillation and domain coverage can repair failures that cache MSE cannot. The residual must be trained for the intended output distribution, and deployment-shaped evaluation is essential.

## What has been conclusively ruled out

1. **Naive static linear KV mapping as a general solution.** It repeatedly misses rollout fidelity across real cross-scale models.
2. **Selecting bridges by cosine or cache MSE.** Approximately 0.99–0.998 cosine can still yield immediate native divergence.
3. **Assuming one-token or task-retention metrics imply native behavior.** Retention above 0.9 can coexist with a 2.45-token rollout prefix.
4. **Broad rank and ridge sweeps without a new causal hypothesis.** Stable fits did not materially change behavioral failure.
5. **Treating mapped-verifier acceptance as native-target acceptance.** They measure different states.
6. **Counting only prefill savings.** Transfer, mapping, target repair, verification, synchronization, and source cost determine total latency.

## Most promising leads, ranked

### Lead 1: Jointly trained cache-compatible drafter and target

Train models so cache geometry and downstream attention behavior are compatible by construction. Optimize native-target KL and rollout survival, not cache MSE. This directly addresses the residual-PCA result showing that the needed target error is not predictable from existing independent-model features.

### Lead 2: Context-conditioned, rollout-aware hidden bridge

The exact boundary-12 hidden oracle passed while the static learned bridge failed despite 0.99 cosine. Train the bridge through target suffix layers on KL32/teacher trajectories. Promote only if it closes a preregistered fraction of the exact-oracle gap on fresh held-out prompts.

### Lead 3: Additional compact side information

Pure source KV may be insufficient. Transmit a low-bandwidth residual code, selected target-layer anchors, or learned latent tokens alongside mapped KV. Measure bytes and encode/decode time so the method still has a credible latency budget.

### Lead 4: Position-aware selective recomputation

Measure causal damage by token position. If error concentrates in sinks and the recent window, recompute only those regions. First prove an oracle upper bound; do not rely on the projected 8×–9× figure.

### Lead 5: Shared-trunk or early-exit model families

The shared-trunk result achieved exactness and >90% acceptance but was slower in aggregate. Co-designing kernels and execution graphs around shared activations may turn this into a win more readily than post-hoc transfer between independent checkpoints.

### Lead 6: Hybrid TTFT-first serving

The replicated 2.089× TTFT gain may be useful where first response latency matters more than exact native equivalence, provided the system explicitly labels the approximate semantics. A safer hybrid could serve provisional tokens while native target prefill catches up, then reconcile before committing output. It must be tested for wasted compute and correction latency.

### Lead 7: Better runtime integration

Fuse mapping with cache write, avoid host synchronization, reduce verifier calls, use paged-cache-compatible kernels, and profile per-stage wall time. The custom runtime lost even when proposal quality was high, while vLLM delivered a positive conventional control.

## Minimum experiment plan to reach a real inference win

1. **Reproduce the positive control at scale.** More prompts and repetitions; require exact outputs and a prompt-bootstrap lower confidence bound above 1.0.
2. **Establish a native-target acceptance benchmark.** Every candidate must be evaluated against the untouched native target, not its mapped state.
3. **Run the boundary-12 rollout-aware bridge pilot.** Compare static ridge, conditioned bridge, and exact hidden oracle on disjoint data. Stop unless KL32 gap recovery improves materially.
4. **Measure a position-band oracle.** Test recent windows, attention sinks, random bands, and shuffled controls before implementing optimized recomputation.
5. **Prototype compact residual transmission.** Plot native-target KL32 and total latency against transmitted bytes.
6. **Integrate only promoted methods into vLLM.** Custom Python timing is diagnostic; the acceptance result must use a production-style runtime.
7. **Report both accounting conventions.** Source-prefill-sunk and full end-to-end cost, plus TTFT, total latency, GPU-seconds, VRAM, and transfer bytes.

## Acceptance bar for success

A deployable result should simultaneously satisfy:

- Native-target exactness under greedy deterministic decoding, or a preregistered quality non-inferiority bar for an explicitly approximate product.
- Native-target proposal acceptance above the frozen threshold.
- Prompt-bootstrap 95% CI lower bound for total speedup above 1.0.
- Faster on a clear majority of held-out prompts across multiple context lengths.
- No hidden second-GPU or source-prefill cost omitted from the primary accounting.
- Reproducible model revisions, sample manifests, hashes, and stage timings.

## Evidence and artifact map

- Consolidated current results: `OUTPUTS.md`
- Historical synthesis and staged roadmap: `cross-model-kv-cache-transfer-experiment-synthesis-roadmap.md`
- ICLR submission package: `paper/iclr2027/`
- Small-to-large summary: `results/kv-transfer-speculative-20260830/small-to-large/summary.json`
- Speculative final summary: `results/kv-transfer-speculative-20260830/final_summary.json`
- High-throughput follow-ups: `results/kv-transfer-speculative-20260830/high-tps-b2/followups/summary.json`
- 1.7B→4B paper-scale evidence: `results/kv-transfer/qwen3-1p7b-to-4b-paper-scale-fp32-eval100-20260810T031000Z/`
- H100 claim audit: `results/kv_transfer_h100_20260809T084345Z/paper_claim_audit.json`
- 32B→8B three-arm result: `results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/three-arm-summary.json`
- Sibling controls: `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/summary.json`
- Recent experiment synthesis: `results/recent_experiment_summary/README.md`
- Best-results visualization: `results/best-results-summary-20260817/README.md`
- DFlash campaign: `DFLASH_KV_CAMPAIGN.md` and `results/dflash-kv-20260831/`
- Ultravox 70B→8B accepted result: `results/ultravox-70b-to-8b-audio-20260830/CO_RESIDENT_NF4_RESULTS.md`
- Ultravox 8B→1B high-throughput result: `results/ultravox-8b-to-1b-audio-20260830/HIGH_TPS_CAMPAIGN_20260903.md`

## Final assessment

The project has moved beyond “does cache transfer execute?” It does. It has also established a reproducible **2×–2.5× TTFT opportunity** in the desired small-to-large direction. The unresolved frontier is converting that provisional-state win into an authoritative native-target state cheaply enough to beat native prefill plus ordinary speculative decoding. The highest-value work is now model/runtime co-design around rollout-aware objectives, compact correction state, selective recomputation, and production-kernel integration.
