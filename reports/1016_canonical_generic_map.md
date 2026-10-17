# Canonical generic map v2 (1.7B → 8B): G2n8

> **Recommendation (2026-10-17, for the user to decide on a re-title).** By the pre-registered generic selection rule (1015
> §10.6: long generic validation first, then generic drift), the recommended canonical map is **G2n8-sup1k**
> (`rc-8660e1807241`: this recipe with the supervised turn capped at 1,024 tokens).
> - It is better on long-val at two fit seeds (−.0034 ± .0009 and −.0025 ± .0006 vs G2n8; 1015 §10.11, §10.18).
> - It ties G2n8 on 17 of 18 plot evals (§2).
> - It uses 44% of the stage-2 supervised tokens.
>
> G2n8 stays the reference. Both maps are drawn in `plots/1013_p1_accuracy.png`.

*2026-10-16.* Evidence: `reports/1015_why_long_output.md` §8–10 (section numbers below refer to it). Run config
`rc-55454b9da9ab`. Supersedes the 1013 generic KVLingo map `rc-a11b3dc31fd7` ("old generic").

## 1. What it is

One linear per-token map, shared by every task. Qwen3-1.7B prefills the context. The map turns its K/V cache into a
Qwen3-8B cache, and Qwen3-8B reads the question and decodes as usual. No eval data is used anywhere in training.

| piece | setting |
|---|---|
| map family | KVLingo: ridge base W0 + a low-rank correction learned by distillation; keys RoPE-free (pre-norm), re-rotated after mapping |
| source layers | **8 per target layer**, a relative-depth band: target layer t (0–35) reads the 8 of the 1.7B's 28 layers nearest c(t) = t·27/35, ties to the lower index (`kvt/layer_selection.py` `relative_depth_scores`) |
| parameters / cost | 72 matrices (36 layers × K, V) of 8,192 → 1,024 ≈ 0.6B params; 1.2 GFLOP / context token (≈ 7.5% of an 8B prefill). Fused apply 4.6 ms per 1k tokens; 1.7B prefill + map 16.6 ms vs 8B prefill 37.3 ms (**2.2× faster prefill**, H200). Decoding is plain 8B |

### Stage 1: ridge base (closed form, unlabeled text)
- **Data:** `domain:generic-mix`, 200 docs × 32,768 tokens = 40 docs per family (code / meetings / web / puzzles / chat,
  §3 below), ≈ 6.5M tokens, K/V rows at stride 16 → 409,600 rows.
- **Solve:** uncentered ridge, λ = 0.01, fp32 (fp64 fallback), per target layer and kind (the KVLingo paper's no-bias form).

### Stage 2: distillation on 8B's own answers (`reasoning:generic-selfstudy` v1, sha256 41ee9cde)
- **Prompts:** 1,380 chat prompts = 276 per family. The first 100 (20 per family) are held out; 1,280 train. Each prompt is
  a context chunk (≤ 7,500 tokens) + one generic instruction:

| family | context | reasoning | instructions (rows) | prompt tokens, median [p10–p90] |
|---|---|---|---|---|
| code | files of one GitHub repo | off | implement a function from its docstring 62, refactor + type hints 61, explain 56, complete the truncated file 50, pytest tests 47 | 1,496 [686–5,549] |
| meetings | consecutive segments of one city-council meeting | off | question about a topic 83, action items / votes 69, what a named speaker argued 65, summarize 59 | 5,696 [1,901–7,478] |
| web | head of a FineWeb-Edu doc | off | continue 75, answer a question 71, main argument 67, summarize 63 | 7,463 [7,225–7,510] |
| puzzles | 92 OpenThoughts (math / science / riddles), 92 Knights & Knaves (3–8 people), 92 FLD.v2 deductions | on | "Solve the problem step by step." | 146 [52–436] |
| chat | an AM-Qwen3-Distilled prompt, as-is | on | — | 80 [30–387] |

- **Responses:** sampled by Qwen3-8B itself during the fit, per-row seeded. Thinking rows use T 0.6, top-p .95, top-k 20;
  thinking-off rows use Qwen3's non-thinking format.
  - Natural length, capped at 4,096 tokens.
  - Thinking-on (n 552): median 4,091, 53% reach the cap.
  - Thinking-off (n 828): median 766, 2% reach the cap.
  - ≈ 2.68M supervised tokens.
- **Loss:** forward KL from 8B's next-token distribution with its own cache to that with the mapped cache, over the
  response tokens (context length ≤ 12,288).
- **Trainable:** a rank-16 correction W = W0 + A·B per matrix (no alpha scaling). W0 is frozen during stage 2 and folded
  in at the end.
- **Optimiser:** effective batch 8, lr 3e-4 constant (5% warmup), grad clip 1.0, seed 0.
- **Stopping:** early stop on the held-out KL (checked every 5 steps, patience 4, cap 640 steps). Stopped at step 115
  (best held-out .1004), i.e. < 1 pass over the 1,280 prompts.

### Data sources and hygiene (`kvt/generic_data.py`, raw files pinned by revision)
| family | source | excluded |
|---|---|---|
| code | `codeparrot/github-code-clean` (Python, permissive file licences) | any repo named like a DevEval project |
| meetings | `lytang/MeetingBank-transcript` (US city councils) | AMI / ICSI (QMSum's sources) |
| web | FineWeb-Edu long docs | the docs any 1013/1014 FineWeb base could have used |
| puzzles | OpenThoughts-114k, K-and-K, hitachi-nlp/FLD.v2 | zebra / grid puzzles (regex), LogiQA2, GSM-Infinite, any ZebraLogic-like generator |
| chat | a-m-team/AM-Qwen3-Distilled | rows used by older maps |

- **ZebraLogic:** any shared word 13-gram with a ZebraLogic test puzzle or question drops the unit.
- **DevEval, QMSum and the long-QA evals:** overlap-based rule (`kvt.domain`).
- **DevEval audit of the final data** (§9.11): 0 eval repos; 1 vendored library file; 13-gram coverage of eval contexts
  .038 vs .039 for matched other GitHub Python.
- **Splits:** units are hashed into three disjoint sides (base pool / stage-2 prompts / scaling stream), so no doc, repo
  or meeting is shared between stages.

## 2. Results so far (paired, clustered 95% CIs vs 1.7B)

| eval | G2n8 | 1.7B | Δ | verdict |
|---|---|---|---|---|
| DevEval 500 (code, ~450-token outputs) | .324 | .274 | +.050 [+.014, +.084] | **beats 1.7B** (ties the DevEval task map .306) |
| ZebraLogic, 274 fresh puzzles (5–8k-token reasoning) | .547 | .609 | −.062 [−.128, +.007] | tie, leaning toward a loss |
| ZebraLogic 200 (eval items) | .510 | .595 | −.085 [−.155, −.015] | loses |

**Every eval in `plots/1013_p1_accuracy.png`** (the plot's own items, prompts, thinking flags, budgets and scorers;
`tools/plot_1013_p1.py --v2-name G2n8`; clustered 95% CIs as the plot; * = CI of G2n8 − 1.7B excludes 0):

| eval | n (clusters) | 1.7B | 8B | old generic (1013) | **G2n8** | G2n8-sup1k | task map | G2n8 − 1.7B | verdict | sup1k − 1.7B | sup1k − G2n8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HellaSwag, reasoning off | 500 (500) | .594 | .744 | .684 | .678 | .684 | — | +.084 [+.052, +.116]* | beats | +.090 [+.058, +.124]* | +.006 [−.008, +.020] |
| PIQA, off | 500 (500) | .734 | .790 | .776 | .768 | .768 | — | +.034 [+.004, +.064]* | beats | +.034 [+.004, +.064]* | +.000 [−.014, +.014] |
| ARC-C, off | 500 (500) | .382 | .552 | .478 | .450 | .460 | — | +.068 [+.030, +.108]* | beats | +.078 [+.040, +.116]* | +.010 [−.006, +.028] |
| QuALITY, off | 500 (50) | .552 | .768 | .594 | .622 | .634 | — | +.070 [+.026, +.114]* | beats | +.082 [+.034, +.128]* | +.012 [−.012, +.034] |
| ContractNLI, off | 500 (50) | .478 | .636 | .632 | .692 | .652 | — | +.214 [+.166, +.264]* | beats | +.174 [+.126, +.222]* | −.040 [−.066, -.016]* |
| BAMBOO, off | 84 (22) | .679 | .869 | .774 | .821 | .833 | — | +.143 [+.070, +.224]* | beats | +.155 [+.076, +.239]* | +.012 [+.000, +.037] |
| LongHealth, off | 200 (10) | .675 | .815 | .540 | .675 | .675 | — | +.000 [−.055, +.055] | tie | +.000 [−.060, +.065] | +.000 [−.035, +.035] |
| LongBench v2, off | 97 (96) | .258 | .443 | .330 | .412 | .464 | — | +.155 [+.040, +.276]* | beats | +.206 [+.091, +.323]* | +.052 [−.010, +.115] |
| ZebraLogic, reasoning on | 200 (200) | .595 | .790 | .185 | .510 | .500 | .790 | −.085 [−.155, -.015]* | loses (fresh 274: tie, −.062) | −.095 [−.165, -.025]* | −.010 [−.070, +.050] |
| QuALITY, on | 500 (50) | .638 | .838 | .630 | .692 | .708 | .720 | +.054 [+.014, +.094]* | beats | +.070 [+.028, +.114]* | +.016 [−.018, +.052] |
| ContractNLI, on | 500 (50) | .628 | .758 | .672 | .740 | .732 | .740 | +.112 [+.068, +.158]* | beats | +.104 [+.062, +.146]* | −.008 [−.040, +.024] |
| BAMBOO, on | 84 (22) | .798 | .893 | .845 | .833 | .869 | .881 | +.036 [−.049, +.127] | tie | +.071 [+.000, +.150] | +.036 [+.000, +.078] |
| LongHealth, on | 200 (10) | .775 | .870 | .520 | .820 | .785 | .780 | +.045 [−.010, +.100] | tie | +.010 [−.060, +.070] | −.035 [−.075, +.010] |
| LongBench v2, on | 97 (96) | .206 | .454 | .299 | .371 | .309 | .330 | +.165 [+.052, +.276]* | beats | +.103 [+.000, +.206] | −.062 [−.125, +.000] |
| DevEval, generation | 500 (76) | .274 | .380 | .218 | .324 | .336 | .306 | +.050 [+.014, +.084]* | beats | +.062 [+.023, +.098]* | +.012 [−.017, +.041] |
| QMSum, generation (judge) | 274 (34) | .322 | .395 | .272 | .334 | .316 | .344 | +.012 [−.016, +.038] | tie | −.006 [−.032, +.020] | −.018 [−.046, +.011] |
| MATH-500, generation (math-verify) | 500 (500) | .712 | .842 | — | .816 | .812 | .794 | +.104 [+.068, +.142]* | beats | +.100 [+.062, +.138]* | −.004 [−.034, +.026] |
| BigCodeBench, generation (pass@1)¹ | 500 (96) | .308 | .492 | — | .458 | .458 | .464 | +.150 [+.108, +.194]* | beats | +.150 [+.109, +.191]* | +.000 [−.036, +.035] |

¹ All BigCodeBench rows use scorer key bcb-score-v1+env-31ee2bc7f098 (the BCB worker with a per-task process-group kill,
after 18270dff). G2n8 was re-scored under it on 2026-10-17: 229 / 500 = .458, the same as under the earlier key
env-dbe2f5ec18a6. Under the new key the plot's 1.7B / task rows read .308 / .464 (were .310 / .448), and G2n8 − 1.7B is
+.150 [+.108, +.194]. The old generic DevEval cell (.218) now comes from the plot's v2-clean store.

**G2n8-sup1k column** (`rc-8660e1807241`, §10.11 of the 1015 report: G2n8's exact 8B turns cut to their first 1,024
tokens; same plot protocol, items, scorers and clustered resamples):
- **vs 1.7B:** beats on 12, ties on 5 (LongHealth off / on, BAMBOO-think, LongBench v2-think, QMSum), loses ZebraLogic
  (−.095).
- **vs G2n8, paired:** a tie on 17 of 18 evals. The one CI that excludes 0 is ContractNLI-off (−.040 [−.066, −.016]).
  With 18 tests, about one is expected by chance. The borderline CIs, all touching 0: LongBench v2-think −.062,
  BAMBOO-think +.036, LongBench v2-off +.052.
- Same picture as the 474 / 500 confirmation runs (ZebraLogic fresh −.007, DevEval +.012): **sup1k and G2n8 are
  equivalent on the evals**. sup1k is better on long generic validation (−.0034 ± .0009) and costs 44% of the stage-2
  supervised tokens.
- The plot (`plots/1013_p1_accuracy.png`, copy `_2generic.png`, both also in `/workspace/lambda_OT/kvt/plots/`) draws
  both maps as solid greens: "generic v2 (G2n8)" and a darker "generic v2-1k (G2n8-sup1k)". Outputs are in
  `/workspace/lambda_OT/kvt/v2_sup1k/` (self-contained: sup1k + G2n8 rows and store entries).

**G2n8 beats 1.7B on 13 of 18 evals, ties on 4 (LongHealth off / on, BAMBOO-think, QMSum) and loses on 1 (ZebraLogic,
which is a tie on fresh puzzles).** It is above the old 1013 generic map on 12 of 16 (slightly below on HellaSwag / PIQA / ARC-C
and BAMBOO-think: .678 / .768 / .450 / .833 vs .684 / .776 / .478 / .845) and matches or beats the per-task maps on ContractNLI-think, LongHealth-think, LongBench v2-think
and DevEval, and ties the task maps on MATH-500 (G2n8 − task +.022 [−.010, +.054]) and BigCodeBench (.458 vs .464 under the new
scorer key; +.010 [−.030, +.052] under the old one).
MATH-500 / BigCodeBench rows: thinking off, seed 0, all 500 items, first pass 4,096 + out-of-budget retry 16,384
(the protocol of their 1.7B / 8B / task rows; the 1013 generic map was never run on them, hence "—"); G2n8 rows in
`/workspace/lambda_OT/kvt/v2_g2n8/reason/{math500,bcb}`. The BigCodeBench seed-0 natives and task map had only their first
200 items scored in the 1015 store; the other 300 were scored on local copies with the same pinned harness (scorer key
bcb-score-v1+env-dbe2f5ec18a6; re-scoring the scored 200 agreed 200/200; all BCB rows are now under env-31ee2bc7f098, footnote ¹). Run notes: natives were recomputed
locally for a check and match the plot's natives exactly; the plot is `/workspace/lambda_OT/kvt/plots/1013_p1_accuracy.png`
(generic bars: "generic v2 (G2n8)" and, since 2026-10-17, "generic v2-1k (G2n8-sup1k)").

## 3. Why each choice (evidence; one knob per contrast unless noted)

**Generic data, five broad families with equal shares.**
- Goal: one map for every task, so no eval data and no per-task maps.
- The families cover the kinds of context a user sends: source code, multi-speaker transcripts, long prose, structured
  problems and chat.
- Equal strata avoid tuning proportions to the evals. When we did tilt toward the hard eval (G4: 50% logic), it gained
  nothing on fresh ZebraLogic (+.004 vs G2n8) and was worse on long generic validation (+.0025 ± .0008 KL).
- Coverage matters a lot. Swapping the FineWeb-only base for the mix (G1, §9.4) moved:
  - DevEval context loss F .322 → .231;
  - DevEval K/V R² .31/.15 → .53/.39;
  - ZebraLogic F .216 → .185.

  FineWeb has almost no code.

**8 source layers per target layer (the old default was 2).**
- A per-token linear map is far more expressive with a wider source band. Fit in-sample on DevEval, F goes .77 / .51 / .32
  / .17 for 2 / 4 / 8 / 28 layers (§9.7), even though R² only rises .69 → .81.
- Out of sample on generic data, 8 cuts the context loss of 2 sharply (FineWeb base only: DevEval .90 → .67, ZebraLogic
  1.05 → .55).
- After stage 2, G1b (ν 2) → G1n8 (ν 8), same data: TF F DevEval .219 → .163, ZebraLogic .181 → .147.
- Base mix + ν 8 together took DevEval pass@1 from .224 (rc-3ba4) to .326 (G1n8).
- Cost stays small (7.5% of an 8B prefill vs ~2% for ν 2).
- *ν 8 kept by user decision (cost / simplicity).* The pool-scale validation rule would prefer ν 12 (.116 vs .124); not
  pursued for now. (ν 16 only wins with 65M tokens of base data, and then it was worse after stage 2: G4n16s65.)

**Stage 2 on 8B's own generated answers (not real text, not another model's answers).**
- The map's job is to make 8B behave as it would with its own cache, so the most direct target is 8B's own continuation
  of the same context.
- Real-text continuations of the same contexts with no generation (G2n8text) were clearly worse (TF F ZebraLogic .191 vs
  .141, DevEval .158 vs .139). The text after a puzzle is a short solution, 0.09× the length of 8B's reasoning.
- Qwen3-235B's answers to short chat prompts (G1n8, same base) were worse on long generic validation (+.026) and on
  ZebraLogic (.425 vs .510 at n 200), with more drift (2.75 vs 2.02).
- The generation is a one-time offline cost (1,380 prompts). Distillation needs 8B forward passes anyway.

**Instructions over real contexts ("self-study"), with reasoning on for puzzles / chat and off for code / meetings / web.**
- Instructions make 8B produce the kinds of output users ask for over a long context (implement, summarise, answer,
  continue), so the map is trained where 8B actually reads the context.
- The thinking flags follow how those task types are normally run (DevEval / QMSum thinking-off; reasoning benches
  thinking-on), so both modes are in training.
- Not separately ablated.

**Answers capped at ~4k tokens, not full length.**
- We tested full natural length directly. G2n8long had a 16k safety cap, with truncation falling from 63% to 3.6% on
  puzzles. It was not better:
  - long validation KL +.0012 ± .0005 (worse);
  - drift not lower (4–8k: 3.20 vs 2.60);
  - ZebraLogic-50 a tie.
- So seeing reasoning to its end is not what limits long outputs (§10.5), and the cap halves generation and training cost.

**A rank-16 correction on a frozen ridge base.**
- The ridge base does most of the reading work in closed form and generalises.
- The learned change is small (relative change K .001, V .037; §8).
- Extra capacity has not helped so far:
  - rank 256 tied rank 16 (1014, older recipe);
  - an MLP correction was flat.
- *Open:* training the whole map directly from the ridge init (G2n8-full) is queued. lr 1e-4 diverged in 2 steps; 3e-5 is
  next.

**Early stopping on held-out KL, not a fixed step count.**
- The old fixed 160 steps were ~10% short of convergence for generic maps (R2 early-stopped at ~280, §9.6).
- Early stopping trains each recipe to its own optimum and avoids over-training (G2n8 stops at 115).

**Not on-policy (the map's own rollouts).**
- One DAgger-style round on the map's own outputs (G3) tied its matched control (+.020 [−.030, .075] on ZebraLogic) and
  barely moved drift (2.75 → 2.39). Not worth its generation-in-the-loop cost.

**Chosen on generic validation, not on evals.**
- Arms are compared on a long generic validation set: 100 held-out prompts with 8B's untruncated answers (§10.5).
- G2n8 is best (.0970). Against it:

  | arm | long-val KL vs G2n8 |
  |---|---|
  | G4 | +.0025 |
  | G4n16s65 | +.0053 |
  | G2n8long | +.0012 |
  | G1n8 | +.0257 |

- Eval scores are reported, never used to pick.
- A generic own-trajectory drift metric (held-out logic / code / chat prompts, never ZebraLogic) is pre-registered as the
  secondary criterion and is running now. Teacher-forced validation cannot see drift.

**Kept from KVLingo defaults, not re-tuned:** uncentered ridge, λ = 0.01, stride 16, 32k-token base docs, relative-depth
(not data-picked) layer bands, pre-norm keys.

## 4. Known limits and open items
- **Bottom line (2026-10-17):**
  - The generic map wins broadly: G2n8 13 / 18 beats, sup1k 12 / 18, and the two tie each other on 17 / 18.
  - ZebraLogic-type long grid reasoning ties to narrowly loses vs 1.7B. The only demonstrated fix is task-specific (task
    map .79).
  - The last generic attempt, an eval-informed constraint-table stage-2 family (`sup1k+ctab`, 1015 §10.16), was
    **refuted** (fresh 274 +.018 [−.033, +.066] vs sup1k; drift unchanged). The question is closed: ZebraLogic-type grid
    reasoning needs a task-specific map.
- **Long reasoning (ZebraLogic, 5–8k tokens): ties 1.7B, does not beat it.** The failure is exposure amplification: the
  map's per-token error is 2.0–2.6× larger along its own long output than along 8B's.
  - Only the per-task map removes it (1.07×).
  - Among generic changes, only the ν 16 base on 65M tokens lowered it (1.51×), but it was worse after stage 2.
  - The generic drift metric decides whether that comes back.
- **ν 8 kept by user decision (cost / simplicity).** The pool-scale validation rule would prefer ν 12 (.116 vs .124); not
  pursued for now.
- **Open one-knob arm:** full-map training (G2n8-full, lr 3e-5; queued).
- **LongHealth:** the old generic map lost to 1.7B there (.540 / .520 vs .675 / .775); G2n8 ties it (off +.000 [−.055,
  +.055], on +.045 [−.010, +.100]). Still below 8B (.815 / .870). Also ties: BAMBOO-think (+.036) and QMSum (+.012).
- **Statistics:** single fit seed (G4's seed-1 refit reproduced its proxies). Natives and the 1013 maps were evaluated on
  H100, the v2 maps on H200 (declared).
