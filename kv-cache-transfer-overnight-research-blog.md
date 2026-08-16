# The Right Place to Learn: What Nine KV-Cache Experiments Taught Us in One Night

*Research notes from an overnight Qwen3 sibling-transfer campaign, 15–16 August 2026*

> **Bottom line:** A KV cache can preserve most of a prompt's useful information without reproducing the target model's trajectory. On Qwen3-4B siblings, the most reliable improvements came from a two-stage adapter: first align representations with static ridge regression, then train a small residual through the target model's 32-step rollout loss. The same residual attached directly to the source cache did not beat ridge. A quadratic residual showed the same pattern. Yet even the best adapters recovered less than half of the strict trajectory gap, the selected linear adapter did not reliably improve free-generation behavior, and the full stack was slightly slower than fresh target prefill at 8K.

## The question

Suppose one model has already read a long prompt. Can a second model take over without reading the prompt again?

The transferable object would be the first model's key-value cache. If the models shared a cache representation, a router could switch from an Instruct model to a Thinking model at a turn boundary and skip the target model's prefill. The practical prize is lower handoff latency. The scientific question is whether the target can continue from a cache it did not create.

Earlier cross-scale experiments changed model width and depth at the same time. This campaign removed those confounders by using `Qwen3-4B-Instruct-2507` and `Qwen3-4B-Thinking-2507`, which share the same 36-layer architecture, width, attention geometry, vocabulary, tokenizer artifacts, and RoPE configuration.

That gave us a clean progression:

1. Establish how close exact-architecture sibling caches already are.
2. Ask whether the transferred cache still carries useful prompt memory.
3. Train against the metric that actually fails: 32-step rollout KL.
4. Change where the learned correction is attached.
5. Add nonlinear capacity.
6. Test whether the 4B finding survives at 30B.
7. Measure whether any of it is economically useful.

## Experiment map

| Step | Question | Result |
|---|---|---|
| 1. 4B sibling baseline | Does identical architecture make caches interchangeable? | No. Linear alignment is high, but strict trajectory fidelity fails in both directions. |
| 2. Prompt-memory benchmark | Does a trajectory mismatch imply that context was forgotten? | No. Direct and ridge caches retained about 92% of native answer evidence above the no-context floor. |
| 3. Direct linear residual | Can rollout-aware training repair the source cache directly? | It improved direct reuse, but did not beat static ridge. |
| 4. Direct quadratic residual | Is pairwise nonlinear structure enough without prior alignment? | No demonstrated gain over ridge. |
| 5. Ridge + linear residual | Does alignment first, behavioral correction second work better? | Yes. KL32 fell 11.1% relative to ridge on the paired 28-sample window. |
| 6. Ridge + quadratic residual | Is nonlinear structure useful after alignment? | Yes. KL32 fell 10.8% relative to ridge on a fresh holdout, but strict promotion still failed. |
| 7. Functional recheck | Does lower forced KL produce better free behavior and memory? | Memory evidence rose weakly, but native-trajectory agreement did not improve. |
| 8. 30B replication | Does the winning stack scale? | Not cleanly. The direct residual helped, while adding it after ridge was 2.1% worse than ridge. |
| 9. H100 latency | Is the adapter already faster than target prefill? | No. It was 4.13× as slow at 1K and 1.083× as slow at 8K. |

Several GPU jobs overlapped. This order follows the chain of scientific questions rather than exact launch timestamps.

## 1. The first surprise: 91% linear alignment is not cache equivalence

The 4B sibling campaign produced an unusually clean representation result. For every one of 36 target layers in both directions, the matching source layer ranked first. Mean exact-layer K/V reconstruction \(R^2\) was about **0.91**, with nearly identical predictability for keys and values.

That removed two old suspects. There was no meaningful depth-warping problem, and the large key/value asymmetry seen in cross-scale transfer disappeared.

But the remaining 9% residual mattered enormously.

For Instruct → Thinking, direct cache reuse produced KL32 of **0.0670**. A selected k=8 ridge map lowered it to **0.0438**, but that recovered only **34.7%** of the direct-to-oracle gap against the preregistered 80% requirement. In the reverse direction, direct reuse was better than mapping: KL32 rose from **0.0500** to **0.0849** after the map.

The old boundary metrics looked much more optimistic. Instruct → Thinking reached next-token agreement of **0.88** with direct reuse and **0.91** with mapping. Perplexity ratios were 1.012 and 1.058. Task retention was 1.004 and 0.972. Yet only 3% and 2% of rollouts, respectively, followed the target trajectory for 32 tokens. Across all four direction/path combinations, the exact prefix lasted only about 7–10 tokens on average.

![The 4B sibling baseline: aligned representations, incomplete trajectory recovery](results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/figures/instruct-to-thinking-overview.png)

This established the campaign's core puzzle:

> A cache can be close in representation space, pass one-token and task metrics, and still fail as a target-trajectory state.

It also established directionality. “Same architecture” is not enough to define a transfer policy. The ordered pair matters.

## 2. The second surprise: trajectory fidelity and usable memory are different axes

A 40-case prompt-memory benchmark tested eight capabilities, with five cases each. Only the context prefix was cached. The Thinking model then consumed a probe and generated greedily from one of four states: native target prefill, mapped Instruct cache, direct Instruct cache, or no cached context.

The original strict scorer appeared disastrous: native, mapped, and direct paths all passed only 10% of cases. But native Thinking itself hit the 512-token limit in 35 of 40 cases. The benchmark was mainly measuring whether a reasoning model stopped and emitted a short answer in the requested format.

A transparent post-hoc evidence scorer instead asked whether the expected answer appeared anywhere in the reasoning trace:

| Cache path | Mean answer evidence | Complete evidence |
|---|---:|---:|
| Native Thinking prefill | **99.4%** | **39/40** |
| Ridge-mapped Instruct cache | **91.9%** | **36/40** |
| Direct Instruct cache | **91.9%** | **36/40** |
| No cached context | 5.6% | 2/40 |

After subtracting the measured no-context floor, both transfer paths retained about **92% of native answer evidence**. Mapping did not beat direct reuse.

![Prompt memory survived even when the exact trajectory did not](results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/figures/prompt-memory-answer-evidence.png)

The sibling campaign's blind judged-quality track pointed in the same conceptual direction. In Instruct → Thinking, direct-reuse responses were preferred to the target oracle in 60 of 95 parsed comparisons, even though direct reuse failed the strict trajectory gate. That is not evidence of target equivalence. It is evidence that exact trajectory matching and perceived response usefulness answer different questions.

The distinction became important for everything that followed:

- **Scientific fidelity:** does the transferred cache reproduce the target model's distribution over a multistep rollout?
- **Product utility:** does the target retain the context and produce an acceptable response?

Neither metric can safely stand in for the other.

## 3. Training on the failure metric worked, but the base state shaped what it could learn

Static ridge minimizes token-level cache reconstruction error. The failing acceptance metric is multistep behavioral KL. The natural next move was to freeze the target model and backpropagate through 32 oracle-forced decoding steps into a small cache adapter.

The first adapter was a per-layer, per-head rank-8 linear residual initialized around direct source-cache reuse. It trained successfully. Validation KL fell, and the final cache was much better than direct injection:

| 4B variant, same 28-sample window | KL32 | Top-1 | Gap recovery |
|---|---:|---:|---:|
| Direct reuse | 0.06683 | 0.8817 | 0.0% |
| Static ridge | **0.04287** | **0.9096** | **35.9%** |
| Direct + rollout residual | 0.04408 | 0.9018 | 34.0% |

The residual validated the end-to-end training path, but it did not beat the closed-form mapper. It won only 8 of 28 paired samples against ridge.

A factorized quadratic residual around the direct cache told the same story. The model

\[
\hat{x}=x+((xA)\odot(xB))C
\]

was selected at rank 2 and trained for 200 steps. On 27 available held-out chunks, its KL32 was **0.04341**, effectively identical to ridge at **0.04348**. The paired 95% interval, `[-0.00765, 0.00751]`, was wide and crossed zero.

This was the useful failure. Both direct-cache adapters had to learn two jobs at once:

1. move the source cache into the target model's coordinate system;
2. repair the remaining errors that affect future predictions.

Static ridge was already good at the first job. So the next hypothesis was not “use a bigger network.” It was “start the behavioral learner from the aligned state.”

## 4. Alignment first, behavioral correction second

The next residual was attached **after** the frozen k=8 ridge mapper:

\[
z=W(x), \qquad \hat{z}=z+BAz.
\]

Everything else remained deliberately small: 32 FineWeb training samples, four validation samples, a frozen target, and the same 28-sample WikiText evaluation window. The selected rank-8 checkpoint reduced KL32 from **0.04287 to 0.03813**, an **11.1% reduction relative to ridge**. It improved 24 samples, regressed on three, and tied one. The paired 95% interval for residual-minus-ridge KL was entirely below zero: `[-0.00696, -0.00251]`.

![Why alignment followed by rollout correction worked on the 4B window](results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/figures/why-ridge-plus-residual-works.png)

The per-sample pattern supported the two-stage interpretation. Residual gain correlated with the error left by ridge at **r = 0.72**. The hardest ridge-error quartile improved 4.1× more than the easiest quartile. The residual appeared to spend its limited capacity where the aligned cache still caused the largest behavioral error.

This was a real incremental result, not a full solution. Total gap recovery rose from 35.9% to **42.9%**, still far below the 80% promotion gate.

That positive result opened three branches that overlapped in wall-clock time: test nonlinear correction after ridge on a fresh holdout, test the selected linear adapter in free generation, and replicate the four-way comparison at 30B. The next three sections follow those questions rather than pretending the GPU jobs ran serially.

## 5. Nonlinearity became useful after linear alignment

On the nonlinear branch, the next test repeated the quadratic experiment, but changed its base:

\[
z=W(x), \qquad \hat{z}=z+Q(z), \qquad Q(z)=((zA)\odot(zB))C.
\]

Six preregistered pilots swept ranks `{2, 8, 32}` and learning rates `{3e-4, 1e-3}`. The frozen rule selected rank 2 at `1e-3`. The final model was reinitialized exactly at ridge, trained for 200 steps on 64 FineWeb-Edu samples with 16 validation samples, and evaluated once on **28 fresh WikiText chunks 29–56**.

| Fresh 4B holdout | Mean KL32 | SE |
|---|---:|---:|
| Direct reuse | 0.068887 | 0.002743 |
| Static ridge | 0.039577 | 0.002739 |
| Ridge + rank-2 quadratic | **0.035304** | 0.002837 |

The quadratic term reduced KL by **10.8% relative to its ridge baseline**. It won 21 chunks, lost six, and tied one. The paired 95% t interval was `[-0.00652, -0.00203]`, with `p = 0.000569`.

![A quadratic correction adds signal after ridge alignment](results/kv-transfer/qwen3-4b-ridge-quadratic-residual-20260816T020630Z/ridge-plus-quadratic-result.png)

The contrast is suggestive:

- `x + Q(x)`, attached to the direct source cache: no demonstrated gain over ridge.
- `W(x) + Q(W(x))`, attached after target-space alignment: a reliable incremental gain over ridge on a fresh holdout.

The most important design difference was the representation on which the correction operated. Because the final evaluations used different holdout windows, this is not a paired causal ablation. It motivates one.

Again, this did not solve transfer. The quadratic adapter recovered **48.8%** of the direct-to-oracle gap. The 80% gate required KL32 at or below 0.01378; the observed value was 0.03530.

## 6. Lower forced KL did not automatically produce a better free rollout

On the functional branch, the selected ridge + linear residual was run through the 40-case benchmark. Answer evidence rose from **91.9% to 96.2%**, and complete evidence rose from 36/40 to 37/40. Floor-normalized evidence retention rose from 92.0% to 96.7%.

But the uncertainty and behavioral metrics matter:

- only five paired cases changed;
- the evidence-score 95% interval included zero;
- first-token agreement stayed exactly 25/40;
- continuation agreement moved from 6.39% to 6.31%;
- exact response agreement remained zero.

![The functional recheck: a weak memory gain without freerunning trajectory gain](results/kv-transfer/qwen3-4b-ridge-nn-prompt-memory-20260816T014500Z/ridge-nn-functional-comparison.png)

So an 11.1% KL32 reduction under oracle forcing did not translate into demonstrated freerunning trajectory improvement on this small benchmark. That is not a contradiction. Oracle forcing repeatedly puts every candidate back on the same token sequence, while free generation compounds its own token choices. It is another reminder that each benchmark defines a distinct product.

## 7. The 30B replication changed the story again

On the scaling branch, the same four-way comparison was run on exact-architecture `Qwen3-30B-A3B` Instruct and Thinking siblings. Its protocol explicitly asked whether the 4B ridge-plus-rollout-residual result scaled. The experiment used 28 frozen 1,024-token WikiText windows and the same 32-step oracle-forced KL objective.

| 30B variant | KL32 ± SE | Top-1 | Change from its base |
|---|---:|---:|---:|
| Direct reuse | 0.020145 ± 0.003161 | 0.9308 | baseline |
| Static ridge | **0.017956 ± 0.002170** | **0.9353** | 10.9% below direct |
| Direct + rollout residual | 0.018833 ± 0.002832 | 0.9342 | 6.5% below direct |
| Ridge + rollout residual | 0.018333 ± 0.002150 | 0.9286 | **2.1% above ridge** |

The direct-base residual produced a statistically positive paired gain over direct reuse: 20 wins, eight losses, `p = 0.0116`. Static ridge had the best point estimate, although its interval versus direct crossed zero. Most importantly, stacking the residual on ridge did **not** reproduce the 4B benefit. It lost to ridge on 17 of 28 samples.

![At 30B, the residual helped the weaker base but not the ridge-aligned base](results/kv-transfer/qwen3-30b-a3b-sibling-20260816T004950Z/30b-four-way-explanation.png)

The mechanism clue repeated in a different form. At 30B, both ridge and the direct residual helped the hardest direct-transfer examples disproportionately. After ridge, residual gain had almost no relationship to remaining error, with **r = 0.13**. A plausible interpretation is that ridge already removed most of the low-dimensional mismatch learnable by this small residual and 32-example training set.

This is a warning against a universal scaling claim. “Ridge then residual” was the best tested 4B recipe, not a model-family law.

## 8. The economics result was sobering

A corrected post-hoc benchmark measured the selected 4B ridge + rank-8 residual at the same integration boundary as the public latency pipeline. Source prefill was treated as sunk. Transfer mapped the first `N-1` cached tokens, applied the residual, then let the target process token `N`. The baseline freshly prefetched all `N` tokens with the target.

| H100 p50 | 1,024 tokens | 8,192 tokens |
|---|---:|---:|
| Ridge + residual transfer, including boundary token | 117.311 ms | 256.692 ms |
| Fresh target prefill | 28.404 ms | 237.002 ms |
| Effective speed | **0.242×** | **0.923×** |

At 1K, transfer took **4.13×** as long as fresh prefill. At 8K, the gap narrowed, but transfer was still **1.083×** as slow. The residual itself added only about 17–21 ms. The static mapper remained the larger cost.

The 8K public verdict missed both the 250 ms p50 gate and the 2× speedup gate. The benchmark used an H100 rather than the product gate's L40S, so it is not a production acceptance result. It is enough to reject the assumption that avoiding target prefill automatically creates a speedup.

## What I would carry forward

### 1. Treat transfer as a staged adapter

The experiments support a modular view:

1. **Coordinate alignment:** use a simple, stable map such as ridge.
2. **Behavioral correction:** train a small residual through the target's rollout loss.
3. **Product validation:** separately test memory, free-generation quality, and latency.

Asking one small residual to perform both alignment and behavioral correction was less effective at 4B.

### 2. Choose the base before choosing the capacity

The direct and ridge-based quadratic experiments used the same basic factorization, rank-selection idea, 32-step objective, and 200-step final training budget. Their most important design difference was the representation seen by the correction, although their final holdout windows differed. The result argues for choosing the base before expanding capacity and for confirming the effect in a paired ablation.

### 3. Preserve three separate scoreboards

A future report should never collapse these into one “quality” number:

- forced trajectory fidelity, such as KL32;
- free response and prompt-memory quality;
- end-to-end serving latency.

This campaign found examples where each pair disagreed.

### 4. Expect ordered-pair and scale dependence

Mapping helped Instruct → Thinking and hurt Thinking → Instruct. Ridge + residual helped at 4B but not at 30B. A router needs evidence for each ordered pair and operating regime, not just architecture compatibility.

### 5. The next high-value experiment is conditional, not merely larger

The residuals here were static across samples. The remaining error may require a correction conditioned on prompt or cache statistics, more diverse training data, or a richer objective that bridges oracle-forced and freerunning behavior. Any such experiment should keep ridge-only, direct-only, and exact-target-prefill controls, use a fresh multi-corpus holdout, and retain the strict 80% gate.

## Final perspective

The night's most encouraging result was not that KV-cache transfer is solved. It is not.

The encouraging result was that the error became more structured. Exact siblings removed depth and width confounders. Ridge removed most of the coordinate mismatch. Rollout-trained linear and quadratic residuals then removed another roughly 11% of the remaining KL on their respective 4B evaluations. Attaching the same ideas to the wrong base did not help. Scaling to 30B exposed the limit of the recipe, and latency exposed the limit of the implementation.

That is a useful research outcome: not a single magic mapper, but a sharper decomposition of the problem.

**First align the state. Then learn what behavior still needs to change. Finally, prove that the changed behavior is useful and cheaper in the real workflow.**

---

## Evidence and reproducibility

All headline results above come from retained reports and machine-readable artifacts:

1. [4B sibling baseline](results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/RESULTS.md)
2. [Prompt-memory benchmark](results/kv-transfer/qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z/RESULTS.md)
3. [Direct-base rollout residual](results/kv-transfer/qwen3-4b-rollout-residual-20260815T233400Z/RESULTS.md)
4. [Direct-base quadratic residual](results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/quadratic-residual-instruct-to-thinking-20260815T235615Z/REPORT.md)
5. [Ridge-base rollout residual](results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/RESULTS.md)
6. [Ridge + residual functional benchmark](results/kv-transfer/qwen3-4b-ridge-nn-prompt-memory-20260816T014500Z/RESULTS.md)
7. [Ridge-base quadratic residual](results/kv-transfer/qwen3-4b-ridge-quadratic-residual-20260816T020630Z/RESULTS.md)
8. [30B sibling replication](results/kv-transfer/qwen3-30b-a3b-sibling-20260816T004950Z/REPORT.md)
9. [Corrected post-hoc H100 latency](results/kv-transfer/qwen3-4b-ridge-rollout-residual-posthoc-latency-20260816T015833Z/README.md)

The experiments use small, mostly single-corpus held-out sets. The 4B forced evaluations contain 27 or 28 samples, the functional benchmark contains 40 cases with five per capability, and the 30B evaluation contains 28 samples with only four validation examples for checkpoint selection. Confidence intervals and negative controls are reported where available, but these are mechanistic experiments, not production benchmarks.
