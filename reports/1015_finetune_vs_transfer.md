# 1015: the strongest fine-tuned Qwen3-1.7B vs task-specific KV-cache transfer (1.7B prefill → map → 8B decode)

Plan: `instructions/1015_finetune_vs_transfer.md`. Its §11 design-review amendments and the coordinator's round-1/2
decisions override the plan where they conflict; they are listed in "Deviations" below.
Code:
- `kvt/sft_small.py`: SFT of the small model, plus held-out `eval-loss`.
- `kvt/deveval_aug.py`: synthetic training items for F1-aug.
- `kvt.reason` arm `A@sft:<name>`.
- Task-stage-2 variants `DistillStage.trace_target` / `trace_loss`, giving T-gold, T-ce and T-filt.
- `tools/ft1015/`: worker, scorer loops, `report.py`, `spec_deveval_eval.json`.

**Question.** Why prefill with the 1.7B, map its cache and decode with the 8B, when we could just fine-tune the 1.7B
(fast prefill AND fast decode)? This report measures accuracy only. Latency and the 4B reference are parked.

## Method (fixed before the results were read)

**Arms.** A fine-tuned (FT) arm is the 1.7B generating alone. A transfer arm is: the 1.7B prefills the context, the task
map translates its cache, and the 8B decodes the question and the answer.

| arm | training text | loss | what is trained | paired with |
|---|---|---|---|---|
| A / B | — | — | — | native 1.7B / 8B |
| T | the 8B's own seed-0 answers to the 454 train items | KL to native 8B (1013 task KVLingo) | rank-16 map adapter (3.5M) | F-KD |
| T-gold | gold reference functions | KL to native 8B on the gold text | map | (data contrast vs T) |
| T-ce | gold | CE of the gold tokens through the mapped cache | map | F1 |
| T-filt | rejection-filtered 8B answers (k = 4, shortest passing) | KL | map | F3 |
| F-KD | the same 8B answers as T | CE + full-vocab KL(8B ‖ 1.7B) on the answer rows | all 1.7B weights | T |
| F1 | gold | CE | all weights | T-ce |
| F1-aug | gold, 454 + 3,632 synthetic items (§ data scale) | CE | all weights | F1 (one variable: data) |
| F3 | filtered 8B answers | CE | all weights | T-filt |
| LoRA r3 / r32 | 8B answers | KL (1013 recipe) | LoRA | old control (H100, 1 sample) |

**SFT recipe.**
- Completion-only CE: the prompt is masked and logits are computed only on the answer rows. The loss is the token-level
  mean over the effective batch of 8 sequences.
- Full FT: fp32 master weights with bf16 autocast, AdamW (wd .01), cosine schedule, 5% warmup, 3 epochs, clip 1.0.
- Micro-batch 1, untruncated items, flash SDPA, per-layer checkpointing.
- One checkpoint per epoch.
- F-KD adds the exact KL to the 8B's logits on the same rows, with weight 1.
- **Standardised F-KD (2026-10-16): trained only on the 8B's FINISHED responses** (out-of-budget / looped dropped;
  `sft_small train --finished-only`). FT ids = the map's train ids minus unfinished 8B responses: DevEval 442 of 454
  (12 out of budget at the 1,024-token first pass), QMSum 1,280 of 1,280. F1 (gold) trains on all 454 = the map's ids.
  Id sets checked against the map's own trace items (`build_trace_items` on its trace file).
- Grid: lr {5e-6, 1e-5, 2e-5} × epoch {1, 2, 3}, seed 0, training on the 454 task-train items (32 repos, disjoint from
  the 76 eval repos).

**Gold targets.** Each target is a fenced ```python block holding the question's signature + docstring and the reference
body. Checked on all 520 train + val items:
- the scorer's extractor recovers the reference body's AST for 520/520;
- the harness passes 520/520.

**Selection: repo-grouped CV (headline), oracle rows labelled.**
- Headline FT rows are selected WITHOUT the eval set: 4-fold CV over the 520 train + val items, folds grouped by
  repository (a fold's repos never appear in its training items; `sft_small.cv_assignment`: groups by size, balanced,
  130 items per fold). For each (lr, epoch) of the grid the recipe is trained on the other 3 folds (390 items; F-KD:
  minus unfinished targets) and generates once (sampling seed 1, k = 1) on the held-out fold; score = pass@1 pooled
  over all 520 held-out items. Rule (pre-registered): argmax; exact ties -> lower lr, then earlier epoch.
- The selected config is refit on the 454 train items (seed 0) and evaluated at k = 4: **F-KD = lr 5e-6, epoch 3**
  (`dv_fkdf_lr5e-06_s0-ep3`, 442 finished targets), **F1 = lr 1e-5, epoch 2** (`dv_f1_lr1e-05_s0-ep2`).
- The same per-recipe lr is applied unchanged to every other benchmark (QMSum, MATH-500, BigCodeBench, thinking-on);
  only the epoch is chosen on each benchmark's val split.
- CV picks are frozen: selection was made on the v2-clean scores before the final TimeOut re-test.
- Oracle rows (best config on the eval set, max over the grid on the same 2 samples) are kept and labelled: they inflate
  FT, which is conservative for claims in transfer's favour. The old F-KD grid (454 targets incl. 12 truncated,
  `dv_fkd_*_s0r`) is a different set of checkpoints from the finished-only F-KD; it is labelled F-KD(454).

CV tables (pass@1 pooled over the 520 held-out items, k = 1; per fold .108-.285; scored under v2-clean):

| F1 (gold CE) | ep1 | ep2 | ep3 |
|---|---|---|---|
| lr 5e-6 | .173 | .173 | .179 |
| lr 1e-5 | .175 | **.192** | .175 |
| lr 2e-5 | .150 | .185 | .179 |

| F-KD (finished-only) | ep1 | ep2 | ep3 |
|---|---|---|---|
| lr 5e-6 | .183 | .181 | **.198** |
| lr 1e-5 | .162 | .169 | .196 |
| lr 2e-5 | .154 | .167 | .181 |

References on the same 520 items: native 1.7B .171, native 8B .296 (seed 1). Every grid point is within ±.03 of the
1.7B, so the argmax is noisy (k = 1); it is the pre-registered rule.

Task maps: one recipe on every bench; supervision = the first ≤ 1,024 tokens of the 8B's seed-0 response on the task's
train items (QMSum config T = 512, but every QMSum response is < 512 tokens, so identical to 1,024).

T's lr is the 1013 value 3e-4, chosen by val trace KL among {1e-4: .0654 (at the step cap), 3e-4: .0635, 1e-3: .0677}.
All three tie on eval (.307 / .306 / .305), so the choice is immaterial.

**Evaluation.**
- The benchmark's protocol: thinking off, t .7 / top-p .8 / top-k 20, first pass at 1,024 tokens, out-of-budget items
  retried at 4,096.
- 500 eval items over 76 repos. Sampling seeds 1–4 (k = 4) or 1–2 (k = 2) per item, labelled per row. Score = the
  per-item mean pass@1.
- Paired differences on identical items, with 95% CIs from a cluster bootstrap over whole repositories (10,000
  resamples, shared across all statistics).

**Pre-registered decision rule.** For an FT arm vs its paired transfer arm, with a margin of ±.03:
- CI of FT − transfer above 0 → FT better;
- lower bound above −.03 → FT non-inferior (and, being faster, FT wins);
- upper bound below 0 → transfer better;
- otherwise inconclusive.
- A CI containing 0 is a tie.

**Scoring hygiene (v2-clean, 2026-10-16).** Every DevEval number in this report is scored ONCE under scorer key
`deveval-score-v2-clean` on one pod (2×H200, 192 cores; 4 harness copies × 12 workers, fixed), from a fresh harness
work dir, then one uniform low-load TimeOut re-test (8 workers; all our scorers paused; load gate ≤ 40; 2026-10-16
21:56–22:42 UTC, load average 13.9 at start / 12.5 at end; 389 files): 0 of 1,693 TimeOut samples passed (1,503 Error,
the rest TimeOut again), so TimeOut under load was failing tests running long, not lost passes.
- Why v2-clean: the earlier `deveval-score-v1-pod2` re-score was contaminated. The harness work dir restored on this
  pod held 3,044 pass_k logs of the old, CPU-loaded pod, and pass_k resumes from a log with the same tag (path + repo +
  completions, no scorer version). 1,792 (file, repo) units "re-scored" under v1-pod2 had in fact reused old-pod
  results. Fix: the scorer version is now part of the tag (a resume can never cross versions); old logs archived;
  every file re-scored from scratch under v2-clean. v1-pod2 rows stay on disk, unread.
- The G2n8 / G4 generic-map DevEval rows drawn in plots/1013_p1_accuracy.png were re-tested in our local mirror of the
  Why session's results, so they can differ slightly from that session's un-re-tested numbers.
- History (v1-pod2, superseded): at controlled load (4 harness copies × 16 workers).
- Why re-score: the first pod scored under heavy CPU load, and that undercounted passes. The same T file gave 140
  passes there vs 149 here, with 9 flips, all fail → pass (TimeOut or Error → Pass).
- Harness repair: the harness tree restored on the new pod held 1,021 Source_Code files that differed from the pinned
  HF tarball (leftover completions). They were restored from the tarball. After that, gold passes 520/520, and the
  reference check file reproduces the original scores exactly (112/112).
- Harness copies: validated identical to the original under load.
- TimeOut rates: 0–0.8% of samples per arm (table below).
- Low-load re-test of every TimeOut row (`tools/ft1015/rescore_timeouts.py`, 4 workers): 128 rows in 68 files,
  16 now pass. The final tables include the re-test.

## DevEval (500 items / 76 repos)

### Main result (v2-clean, final: after the uniform low-load TimeOut re-test — 0 of 1,693 TimeOut samples became passes,
1,503 re-tested as Error; every number below is unchanged at 3 decimals)

Rows are k = 4 unless marked. Δ columns are paired, with repo-clustered 95% CIs. Headline FT rows = repo-CV selected.

| arm | k | pass@1 [95% CI] | − A | − T | gap closed (arm−A)/(B−A) |
|---|---|---|---|---|---|
| A, 1.7B native | 4 | .252 [.215, .289] | — | −.056 [−.086, −.025] | — |
| B, 8B native | 4 | .391 [.340, .441] | +.140 [+.109, +.170] | +.084 [+.057, +.112] | 100% |
| **T**, task KVLingo map (training seed 0) | 4 | **.307 [.259, .355]** | **+.056 [+.025, +.086]** | — | 40% [20%, 57%] |
| T, training seed 1 | 2 | .304 [.252, .355] | +.052 | −.003 [−.020, +.013] | 38% |
| T lr1e-4 / T lr1e-3 | 4 | .309 / .308 | +.058 / +.057 | +.003 / +.002 (ties) | 42% / 41% |
| T-gold | 4 | .306 [.258, .355] | +.055 | −.001 [−.020, +.019] | 39% |
| T-ce | 4 | .284 [.247, .323] | +.033 [+.010, +.057] | −.022 [−.051, +.006] | 24% [7%, 40%] |
| T-filt | 2 | .312 [.261, .363] | +.060 [+.027, +.094] | +.005 [−.011, +.021] | 43% |
| **F-KD, repo-CV selected** (lr5e-6 ep3, 442 finished; `dv_fkdf_lr5e-06_s0-ep3`) | 4 | **.259 [.218, .299]** | +.007 [−.012, +.026] | **−.049 [−.081, −.017]** | 5% [−9%, 17%] |
| **F1, repo-CV selected** (lr1e-5 ep2; `dv_f1_lr1e-05_s0-ep2`) | 4 | **.249 [.212, .287]** | −.003 [−.025, +.020] | **−.058 [−.096, −.022]** | −2% [−19%, 14%] |
| F-KD(454) oracle (lr5e-6 ep1; best of 9 on eval; 454 targets incl. 12 truncated) | 2 | .257 [.218, .297] | +.005 | −.050 [−.079, −.022] | 4% |
| F-KD(454) lr1e-5 ep2 (the former oracle, `dv_fkd_lr1e-05_s0r-ep2`) | 4 | .259 [.218, .301] | +.007 | −.049 [−.077, −.020] | 5% |
| F1 oracle (lr5e-6 ep1; best of 9) | 4 | .257 [.217, .297] | +.005 | −.051 [−.083, −.017] | 4% |
| F1-aug oracle (lr1e-5 ep3; best of 3) | 4 | .254 [.208, .301] | +.002 | −.053 [−.095, −.011] | 1% |
| F3 oracle (filtered 8B answers, lr5e-6 ep3; best of 3) | 2 | .267 [.227, .308] | +.015 [−.008, +.039] | −.040 [−.076, −.005] | 11% |
| LoRA r3 / r32 (1013 KL recipe; H100 generations, seed 0 only) | 1 | .264 / .260 | ties with A | −.043 / −.047 | |

Pre-registered comparisons (FT − transfer, margin ±.03), all paired:

| FT | transfer | FT − transfer [95% CI] | verdict |
|---|---|---|---|
| **F-KD, repo-CV selected** | T (same teacher, items minus 12 unfinished, loss family) | −.049 [−.081, −.017] | **transfer better** |
| **F1, repo-CV selected** | T-ce (same gold, CE) | −.035 [−.060, −.011] | **transfer better** |
| **F1, repo-CV selected** | T | −.058 [−.096, −.022] | **transfer better** |
| F-KD(454) oracle | T | −.050 [−.079, −.022] | transfer better |
| F1 oracle | T-ce / T | −.028 [−.052, −.004] / −.051 [−.083, −.017] | transfer better |
| F3 oracle | T-filt / T | −.045 [−.081, −.010] / −.040 [−.076, −.005] | transfer better |
| F1-aug oracle | T | −.053 [−.095, −.011] | transfer better (all CIs < 0) |
| F1-aug oracle | F1 oracle (data contrast) | −.003 [−.034, +.030] | no gain from 9× data |

Every grid point of every FT family is below T on eval (full grid below; CIs of FT − T all < 0).

### The FT baseline works; it does not generalise

**D1, held-out loss.** Measured on the 66 val items (2 repos) that no s0 refit saw. Columns: KL(8B ‖ model) on the 8B's
val-trace answer rows (the rows and quantity of T's val KL), CE on those traces, and CE on gold. A full-forward check
reproduces the logits_to_keep CE exactly (.667197).

| model | KL to 8B | CE 8B traces | CE gold |
|---|---|---|---|
| base 1.7B | .479 | .528 | .883 |
| F-KD lr1e-5 ep1 / 2 / 3 | **.183** / .194 / .204 | .339 / .335 / .338 | .494 / .555 / .578 |
| F1 lr5e-6 ep1 / 2 / 3 | .389 / .428 / .455 | .564 / .600 / .624 | **.356** / .366 / .376 |
| (T, the map, for reference) | **.0635** | | |

F-KD cuts the held-out KL to the 8B by 62%, but it stays at 2.9× (ep1) to 3.2× (ep3) T's KL. F1 halves the held-out
gold CE. No checkpoint is worse than base, and held-out loss is lowest at epoch 1, which is part of the oracle grid.

**D2, in-sample pass@1.** The 454 train items, seed 1 (v2-clean: identical to v1-pod2). Diagnostic checkpoints: F1 lr5e-6
ep3 and the F-KD(454) lr1e-5 ep2 grid point (not the CV picks).

| | A | F1 lr5e-6 ep3 | F-KD lr1e-5 ep2 | 8B |
|---|---|---|---|---|
| pass@1 | .183 | **.410** | .330 | .317 |

F1 memorises its training repos (+.227 over A). F-KD reaches the 8B's own in-sample pass rate. On eval repos both are
back at A + .01. Training took effect; the gain does not transfer to unseen repositories.

### Data scale (F1-aug)

**Synthetic items.** Built from the 32 train repos' own source (pinned HF tarball; never val or eval repos):
- every non-test function / method with a docstring and a 2–80-line body that is not one of the 1,825 DevEval items;
- rendered with DevEval's exact template, which regenerates 520/520 official train + val prompts character-identically;
- gold in the same fenced format, 3,632/3,632 passing the extractor check;
- selected round robin over repos, capped at ≈8×.

Training held fixed vs F1 lr1e-5: full FT, CE on gold, eff. batch 8, seed 0, 3 epochs (steps scale with n: 1,533 vs 171).

| | ep1 | ep2 | ep3 |
|---|---|---|---|
| F1 lr1e-5 (454 items) | .237 | .256 | .250 |
| F1-aug lr1e-5 (4,086 items) | .256 | .247 | .260 |

Pre-registered reading:
- At k = 2, epoch 3 looked best (.260 under v1-pod2). Its k = 4 confirmation is **.254** (v2-clean).
- F1-aug − T upper bound is below 0 (−.053 [−.095, −.011], v2-clean): **transfer beats even 9×-data gold FT**.
- F1-aug − F1 = −.003 [−.034, +.030] (v2-clean), lower bound not above 0: **FT is not data-limited** at this scale.

### Where the edge comes from

**H1, whose decoder.** Items are split by native A / B on sampling seeds 1–2 (pass = mean ≥ .5). A and B are reported on
the disjoint seeds 3–4, so there is no regression to the mean. T and F-KD use all their own samples. F-KD = the repo-CV
selected F-KD (`dv_fkdf_lr5e-06_s0-ep3`).

| stratum | items | A | B | T | F-KD | F-KD − T [95% CI] | gap closed by T |
|---|---|---|---|---|---|---|---|
| B-only (8B passes, 1.7B fails) | 90 | .078 | .778 | .433 | .181 | **−.253 [−.344, −.162]** | 51% [39%, 63%] |
| A-only | 17 | .647 | .176 | .426 | .397 | −.029 (n = 17: not interpretable) | — |
| both | 125 | .836 | .912 | .778 | .816 | +.038 [−.046, +.124] | — |
| neither | 268 | .006 | .032 | .037 | .016 | −.021 [−.039, −.005] | — |
| interaction, B-only − rest | 500 | | | | | −.249 [−.340, −.157] | |

- Prediction confirmed: FT − T < 0 on B-only items, with the CI excluding 0.
- On the B-only items, T recovers half of the 8B's advantage and FT almost none.
- On "both" items they tie.

**H3, knowledge vs copying.** Items are split at the median share (.33) of reference-body identifiers that do not
appear in the shown context.

| half | items | T − F-KD [95% CI] |
|---|---|---|
| high out-of-context | 227 | +.051 [+.005, +.099] |
| low out-of-context | 273 | +.047 [+.005, +.090] |
| interaction (high − low) | 500 | +.004 [−.059, +.067] |

**Not supported.** T's edge is the same whether or not the needed names are visible in the context.

### Verdict (DevEval)

**Why use the 8B's decode over fine-tuning the 1.7B?** On DevEval, every reasonable way of fine-tuning the 1.7B on the
task leaves it tied with the untuned 1.7B on unseen repositories (F3 at most +.017):
- CE on gold;
- KD on the 8B's own answers (the same teacher, data and loss family as the map);
- CE on rejection-filtered 8B answers;
- 9× more gold data;
- the old LoRA controls.

The repo-CV selected F-KD and F1 sit .049 / .058 below transfer, and each FT family's best config on eval sits
.040–.053 below it; every CI excludes 0, even though the best-on-eval selection favours FT.

The FT baseline is not broken:
- it memorises its training repos (in-sample +.23);
- it moves its held-out distribution toward the 8B (KL −62%).

It does not generalise to new repositories.

Transfer's advantage is concentrated on the items only the 8B can solve: B-only items, where T recovers half of the 8B's
lead and FT none. It is not about out-of-context API names. So on this task the 8B's decoding carries capability that
task fine-tuning of the 1.7B cannot instil from the available data. Transfer delivers 40% of the 8B's gain at 1.7B
prefill cost.

### Caveats

- One task.
- Latency was not measured: the GPUs were throttled and the user parked it. So "transfer is worth it" is shown for
  accuracy only.
- Cost profile: DevEval contexts are short (p50 ≈ 900 tokens) and outputs long (≈ 450 tokens). Transfer therefore runs
  at close to 8B cost here, while plain 8B scores .391. Transfer's prefill saving matters most when inputs are long and
  outputs short, which is exactly where it failed (QMSum, below).
- The 4B reference is parked. Earlier, 4B native scored .356 (old scorer key), above T; this report does not compare
  against it.
- Headline FT rows are repo-CV selected (k = 1 CV: noisy argmax). Oracle rows favour FT: max over 9 (F-KD, F1) or 3
  (F1-aug) configs at k = 2.
- F3, T-filt and T seed 1 are at k = 2. Everything else in the main table is at k = 4.
- Single training seed for every FT config.
- T is reported from training seed 0 (k = 4). Seed 1 (k = 2) agrees (.304).
- The synthetic F1-aug items come only from the train repos, with their own docstrings rather than DevEval-written
  requirements.
- Dropped for GPU time: F2 LoRA r64, the second extra T seed, val pass@1 of the T lr sweep. (Repo-CV selection was
  run on 2026-10-16 and is now the headline selection.)

**Done:** T seed 1, T-filt, F3, the k = 4 follow-ups (F1 oracle, F1-aug ep3, T-ce), and the low-load TimeOut re-test.
**Not done (dropped for GPU time):** F2, the second extra T seed, val pass@1 of the T lr sweep.

<details><summary>Full FT grid (v2-clean, final; pass@1, k = 2 except F-KD(454) lr1e-5 / 2e-5 and F1 lr5e-6 ep1 at k = 4; Δ vs T)</summary>

| config | ep1 | ep2 | ep3 |
|---|---|---|---|
| F-KD(454) lr5e-6 | .257 (−.050) | .253 (−.054) | .247 (−.060) |
| F-KD(454) lr1e-5 | .251 (−.057) | .259 (−.049) | .259 (−.049) |
| F-KD(454) lr2e-5 | .243 (−.064) | .241 (−.066) | .252 (−.056) |
| F1 lr5e-6 | .257 (−.051) | .250 (−.057) | .244 (−.063) |
| F1 lr1e-5 | .237 (−.070) | .256 (−.051) | .250 (−.057) |
| F1 lr2e-5 | .217 (−.090) | .208 (−.099) | .227 (−.080) |
| F3 lr5e-6 | .246 (−.061) | .263 (−.044) | .267 (−.040) |
| F1-aug lr1e-5 | .256 (−.051) | .247 (−.060) | .254 (−.053) |
| F-KD finished-only lr5e-6 ep3 (CV pick) | | | .259 (−.049), k = 4 |
| F1 lr1e-5 ep2 (CV pick) | | .249 (−.058), k = 4 | |

Every Δ vs T has its 95% CI below 0. Mean generated tokens: F1 / F1-aug ≈ 220 (the gold format has no explanation); F-KD, A, B and T
≈ 430–460.

</details>

<details><summary>TimeOut rates (share of scored samples)</summary>

- A .40%, B .30%, T .40%, T lr1e-4 .70%, T lr1e-3 .80%, T-gold .30%, T-ce .50%.
- F-KD .20–.50%, F1 .10–.20%, F1-aug 0–.10%, LoRA 0–.40%.
- Every arm is below 1%.

</details>

## QMSum (274 queries / 34 meetings; key-fact recall, Gemini 2.5 Flash judge, frozen key facts)

**Pre-registered hypothesis.** Transfer's edge over FT comes from capability that only the 8B has and that FT cannot
instil on unseen groups. On summarisation, FT learns the transferable style, so T − F ≈ 0 on QMSum, while T − F =
+.047 on DevEval.
- **Supported** if the interaction Δ_DevEval − Δ_QMSum (Δ = T − F\*) has its CI above 0 AND T − F\* on QMSum has its
  upper bound below +.03.
- **Falsified** if T − F\* on QMSum has its lower bound above 0.
- Otherwise **inconclusive**.

**Design.**
- Arms: A, B, T (the 1013 task map rc-4b3e9ddea946), F-KD and F1 (gold human references).
- **Standardised (2026-10-16): lr per recipe from DevEval repo-CV, applied unchanged: F-KD lr 5e-6 (finished-only; all
  1,280 QMSum targets are finished), F1 lr 1e-5** (`q_fkdf_lr5e-06_s0`, `q_f1_lr1e-05_s0`). The first run (F-KD lr1e-5,
  F1 lr5e-6, chosen before the CV existed) is kept below, labelled "old lr".
- Training: full FT on 1,280 train queries (178 meetings, disjoint from the test meetings), 3 epochs, eff. batch 16,
  contexts up to 27k tokens untruncated.
- Memory smoke on the 2 longest items: peak 84 GB (KD) / 67 GB.
- **Epoch chosen on VAL**, not oracle: key-fact recall on the 100 val queries (13 meetings), k = 2, with val key facts
  extracted once using the frozen eval prompt and judge.
- F\* = the better of F-KD and F1 on val.
- Test at k = 4.

**Val selection** (recall, k = 2):

| config | ep1 | ep2 | ep3 | words ep1/2/3 |
|---|---|---|---|---|
| **F-KD lr5e-6 (repo-CV lr)** | .351 | .360 | **.373** | 74 / 76 / 75 |
| **F1 lr1e-5 (repo-CV lr)** | .265 | .280 | **.297** | 70 / 63 / 65 |
| F-KD lr1e-5 (old lr) | **.369** | .346 | .348 | 76 / 74 / 74 |
| F1 lr5e-6 (old lr) | .243 | .283 | **.293** | 63 / 67 / 64 |

F\* = F-KD lr5e-6 ep3 (old lr run: F-KD ep1).

**Test** (k = 4, CIs from a meeting-clustered bootstrap):

| arm | recall [95% CI] | − A | − T | gap closed | words | ROUGE-L |
|---|---|---|---|---|---|---|
| A 1.7B | .329 [.292, .368] | — | −.002 [−.024, +.020] | — | 78.7 | .199 |
| B 8B | .394 [.355, .430] | +.064 [+.036, +.094] | +.062 [+.039, +.085] | 100% | 72.0 | .202 |
| T (rc-4b3e9ddea946) | .332 [.302, .363] | +.002 [−.020, +.024] | — | 3% [−46%, 30%] | 74.4 | .198 |
| **F-KD lr5e-6 ep3 (repo-CV lr, val-selected epoch)** | **.358 [.323, .393]** | +.029 [+.010, +.047] | **+.026 [+.010, +.043]** | 44% [21%, 64%] | 73.3 | .201 |
| **F1 lr1e-5 ep3 (repo-CV lr, val-selected epoch)** | .308 [.276, .339] | −.022 [−.056, +.010] | −.024 [−.054, +.003] | −34% | 59.6 | .253 |
| F-KD lr1e-5 ep1 (old lr; val-selected) | .350 [.312, .389] | +.021 [+.001, +.040] | +.019 [+.000, +.039] | 32% | 75.5 | .206 |
| F1 lr5e-6 ep3 (old lr; val-selected) | .302 [.268, .334] | −.028 [−.056, −.000] | −.030 [−.055, −.007] | −43% | 60.3 | .253 |

Pre-registered FT − T (margin ±.03): F-KD +.026 [+.010, +.043] → **FT better**; F1 −.024 [−.054, +.003] → inconclusive.

**Pre-registered test** (`tools/ft1015/interaction.py`, spec `tools/ft1015/spec_interaction_v2.json`; DevEval F\* = the
repo-CV selected F-KD, v2-clean after the TimeOut re-test; QMSum F\* = F-KD lr5e-6 ep3):

| | Δ = T − F\* [95% CI] |
|---|---|
| DevEval | +.049 [+.017, +.081] |
| QMSum | −.026 [−.043, −.010] |
| **interaction Δ_DevEval − Δ_QMSum** | **+.075 [+.040, +.111]** |

**SUPPORTED** (first run with the old lrs and the DevEval oracle: +.066 [+.031, +.100]).
- On QMSum the standardised F-KD now beats T (upper bound −.010).
- The interaction is carried by both benches in opposite directions.
- F-KD's recall edge is not length-driven: 73.3 vs 74.4 words.
- F1 on human references writes shorter, more reference-like summaries (ROUGE-L .253), with lower recall.

**Strata by per-item B − A tercile** (split on A/B seeds 1–2; A/B measured on seeds 3–4), T − F\*:

| tercile | items | T − F\* |
|---|---|---|
| low | 62 | −.049 [−.084, −.014] |
| mid | 114 | −.020 [−.042, −.003] |
| high | 98 | −.018 [−.051, +.015] |

T has no edge even where the 8B helps most.

**D1 on QMSum: mechanism.** Same quantity as on DevEval: exact KL(8B ‖ model) on the 8B's val-trace answer rows (first
512 tokens).

| model | KL to 8B (val) | CE 8B traces | gold CE |
|---|---|---|---|
| base 1.7B | 1.770 | 1.934 | 5.485 |
| F-KD ep1 / ep2 / ep3 | **.653** / .685 / .757 | .880 / .894 / .952 | 3.04 / 3.33 / 3.62 |
| F1 ep3 (gold) | 1.514 | 1.762 | **2.008** |
| **F-KD lr5e-6 ep3 (standardised)** | .702 | .910 | 3.33 |
| **F1 lr1e-5 ep3 (standardised)** | 1.616 | 1.861 | 2.082 |
| T, the map (rc-4b3e9ddea946 early-stop best; ridge base 2.010) | **.559** | | |

- Ratio R = KL(8B ‖ F-KD) / KL(8B ‖ T) on the same val rows. DevEval: 2.9 (F-KD(454) ep1) / **3.08** (standardised
  F-KD, .196 vs .0635). QMSum: 1.17 (old lr ep1) / **1.26** (standardised, .702 vs .559).
- The prediction (≤ 1.5× on QMSum) holds; the refutation (≥ 2.5×) does not.
- Mechanism: transfer wins where the map gets much closer to the 8B than fine-tuning can. On QMSum it cannot: the map
  is only a little closer than F-KD.

**Descriptive: gap closed by T per context-length tercile** (k = 4). On QMSum, length is confounded with the meeting.

| bench | tercile (median ctx tokens) | T − A | gap closed |
|---|---|---|---|
| DevEval | short (211) / mid (913) / long (3,168) | +.072 / +.038 / +.061 | 57% / 24% / 45% |
| QMSum | short (6.9k) / mid (11.7k) / long (19.9k) | +.001 / −.018 / +.024 | 1% / −30% / 26% |

QMSum shows no recovery at its shortest contexts either, and neither does the span diagnostic below.

**Span diagnostic: is QMSum's failure long-context map quality?** (round 4, pre-registered.)
- Items: the 238 eval *specific* queries, scored with the same frozen key facts and judge.
- Context: only the annotated `relevant_text_span` turns (`qmsum_span`, prefill p50 ≈ 700 tokens, max 9.5k) instead
  of the whole meeting.
- The same map, with no retraining. k = 2.
- Rule, on GC = (T − A) / (B − A) over spans:
  - B − A < .04 or its CI includes 0 → inconclusive;
  - GC ≥ .35 with T − A's CI excluding 0 → (a) long-context map quality;
  - GC ≤ .15 → (b) the map does not carry the 8B's QMSum edge even on short contexts;
  - otherwise partial.

| context | A | B | T | B − A [95% CI] | T − A [95% CI] | GC [95% CI] |
|---|---|---|---|---|---|---|
| relevant spans | .467 | .515 | .442 | +.048 [+.023, +.073] | **−.024 [−.050, −.002]** | **−51% [−186%, −3%]** |
| full transcript (same 238 queries, seeds 1–2) | .320 | .392 | .328 | +.072 [+.033, +.111] | +.008 [−.024, +.041] | 11% [−61%, 46%] |

**Reading (b).** With short span contexts the 8B still beats the 1.7B (+.048), but the mapped cache does not deliver
that edge; T is even slightly below A. So QMSum's failure is not the map degrading on long contexts.

Caveat: the map was trained on full transcripts, so spans are a distribution shift for it. A span-trained map was not
tested.

## Overall answer

**Why use the 8B's decoding over fine-tuning the 1.7B?**

On code completion in unseen repositories (DevEval), the 8B's decoding is worth it:
- no fine-tune of the 1.7B gets beyond the untuned 1.7B — CE on gold, KD on the 8B's own answers, filtered answers,
  or 9× more gold data;
- transfer keeps 41% of the 8B's gain, and is about +.05 better than every fine-tune;
- the gain sits on the problems only the 8B can solve.

On meeting summarisation (QMSum), the answer is no:
- the map recovers essentially none of the 8B's advantage, even when the context is cut to the short relevant spans;
- the standardised KD-fine-tuned 1.7B beats transfer (+.026 [+.010, +.043]; the first run with the old lr: +.019, a tie);
- the map gets only 1.26× closer to the 8B than the fine-tune (held-out KL), against 3.08× on DevEval.

Across the other eight benches (2026-10-16, the standardised recipes; details in the MATH-500 / BigCodeBench and
thinking-on sections):
- generation, k = 4: MATH-500 and BigCodeBench behave like DevEval: every FT arm is clearly below T (F-KD −.069 /
  −.141), T closes 67% / 74% of the gap;
- thinking-on QA, seed 0: T beats F-KD clearly on ZebraLogic (+.095), QuALITY (+.066) and BAMBOO (+.083); they tie on
  ContractNLI, LongHealth and LongBench v2; FT is never clearly ahead of T on a thinking-on bench;
- QMSum stays the one bench where the KD-fine-tuned 1.7B beats transfer.
- The held-out KL ratio R predicts the extremes (R >= 2.5 → T wins on 4 of 5 benches; R <= 1.5 → no T edge) but does not
  rank the benches (Spearman ρ = .44, p = .10).

**Tally over all 10 benches (transfer T vs the standardised fine-tuned 1.7B):** transfer clearly better on 6 (DevEval,
MATH-500, BigCodeBench, ZebraLogic, QuALITY, BAMBOO), ties on 3 (ContractNLI, LongHealth, LongBench v2), FT better on 1
(QMSum). The generation benches are at k = 4 samples, the thinking-on benches at k = 1 (seed 0), so their ties are wide.

**Scope.** The 4B native is at or above T on several benches (seed 0: MATH-500 .852, DevEval .356, QMSum .380), and
latency was not measured. The claim is therefore "transfer vs a fine-tuned 1.7B", not "transfer vs every alternative".

So transfer pays off where the decoder needs capability that cannot be fine-tuned into the small model from the
available task data, and the map can deliver the 8B's cache faithfully. Two things are not shown here:
- latency, which was parked;
- the 4B reference, also parked: earlier 4B native scored .356 on DevEval and .380 on QMSum under older scorer keys,
  i.e. above T on both.

## MATH-500 and BigCodeBench (builder 2): pre-registration

Written 2026-10-16, before any eval number was seen. Code: `kvt/gen_math500.py`, `kvt/gen_bcb.py`,
`tools/math_verify_worker.py`, `tools/bcb_worker.py`, `tools/bcb_harness.sh`; tests `tests/kvt/test_b2_gen.py`.

**Shared protocol (as DevEval / QMSum).**
- Thinking off, sampling t .7 / top-p .8 / top-k 20.
- The CONTEXT is the part the 1.7B prefills and the map transfers: the problem statement (MATH) or the complete prompt
  (BCB). The 8B reads only a fixed instruction natively. Otherwise transfer would trivially equal the 8B.
- Arms: A, B, Bq (8B without the context), T, F-KD, F1.
- T = the task KVLingo map with the 1013/1014 recipe: `sweeps/1013_task_deveval_kvlingo.json` analogue, KL on the 8B's
  seed-0 thinking-off responses, at most 1,280 train item-views, early stopping on the task val split.
- F-KD / F1 follow builder 1's standardised recipe:
  - lr fixed from DevEval;
  - epoch chosen on the bench's val split by the task metric;
  - F-KD trains only on finished 8B responses;
  - FT trains on the map's train ids.
- Eval at k = 4 (seeds 1–4) plus seed 0 for the plot. Paired cluster-bootstrap CIs vs T and vs A. Ties are ties.
- Mechanism number: R = val KL(8B ‖ F-KD) / val KL(8B ‖ T).

**Go rule (pilot).** Native A and B, seed 0, on the first 50 eval items of each bench (the eval order is a hash order,
so this is a uniform sample). Proceed with a bench only if B − A ≥ .08 on the pilot. Otherwise report and stop that
bench.

**Budget rule.**
- The pilot runs with a first pass of 1,024 tokens and retries out-of-budget items at 4,096.
- The final first pass stays 1,024 if A's and B's first-pass out-of-budget rates are both ≤ 10% on the pilot; else 2,048.
- The retry budget stays 4,096 unless more than 5% of items are still out of budget after the retry; then 8,192.
- Fixed before the full eval. Out of budget after the retry = wrong.

**MATH.**
- Eval: HuggingFaceH4/MATH-500 @ 6e4ed1a2 (500).
- Train pool: EleutherAI/hendrycks_math @ 21a56338 train (7,500 problems with worked solutions), minus:
  - solutions without a box (0);
  - problems whose normalised text equals a MATH-500 problem (0);
  - within-train duplicates (2).
- Val = 100 problems stratified by subject × level (proportional allocation). kvt.taskdata's 10% rule caps val at 100.
- Train = 7,398 in seeded order; the first 1,280 are used, as for every task map.
- Question: "Solve the problem above. Put your final answer within \boxed{}."
- Score: the reply's last `\boxed{}` vs the key with math_verify 0.8.0, run in its own venv: `verify(parse("$key$"),
  parse("$pred$"))`. No box = wrong. The key of a train/val item = the last box of its gold solution.
- Clusters = problems (iid).
- Gold checks:
  - MATH-500 reference solutions' boxes vs their answers (rate reported);
  - every train/val gold solution scores as correct through the scorer path.
- Contamination probe: greedy continuation of the first half (tokens) of 50 MATH-500 problems (and 50 train problems
  as a reference), 1.7B and 8B. Verbatim = the next min(32, rest) tokens are reproduced exactly; count reported.

**BigCodeBench.**
- Data: bigcode/bigcodebench @ b74c0d0b v0.1.4, complete prompts, 1,140 tasks.
- Context: the complete prompt (imports + signature + docstring), fenced.
- Question: "Please provide a self-contained Python script that solves the problem above in a markdown code block." This
  is the official chat instruction.
- Scoring:
  - harness `bigcode-project/bigcodebench` @ 09dd993f: its `sanitize` + calibrated program (`code_prompt + pass +
    solution`) + `untrusted_check` with its default limits (30 GB AS/data, 10 MB stack, 240 s);
  - pinned requirements-eval.txt in a Python 3.10 venv on local disk;
  - ≤ 48 workers.
- **Gold check first.** Every reference program runs 3 times. Scorable = passes all 3. Failing tasks are dropped from
  eval and training, and reported.
- **Library-disjoint split.**
  - CORE = non-stdlib libraries used by ≥ 20% of tasks (pandas, numpy, matplotlib). They are treated as background,
    like the stdlib.
  - Group = the task's rarest non-stdlib, non-core library; otherwise `core:`/`std:` + its rarest stdlib module.
  - Groups with > 60 tasks go to train.
  - The rest, in a hash order: eval up to ~500 (≤ 520), val ~60 (≤ 75), train the remainder. No group is in two splits.
  - Justification: union-find over shared non-stdlib libraries puts 800 / 1,140 tasks in one component (375 even
    without the core three). The plain rarest-library rule gives 3 core-stack groups of 104–152 tasks that would
    dominate the eval bootstrap.
  - Pre-gold-check sizes: eval 503 / 95 groups (largest 47), val 70 / 17, train 567 / 48.
  - **Consequence: the eval contains none of the big-library groups** (sklearn 126, scipy 82, seaborn 68,
    `core:matplotlib` 67; all are train). It tests unseen, rarer libraries plus core-stack/stdlib tasks. The eval's
    library mix is reported with the results.
- Cluster bootstrap by group.
- F1 gold target = the reference function (prompt + canonical body) in one fenced block. All train/val gold targets
  must pass through the generation scorer path.

### Builder-2 pilot and gold checks (2026-10-16)

**Gold / harness checks.**
- MATH: the boxes of the MATH-500 reference solutions verify against their answers 500/500. Train/val gold solutions
  pass the scorer path 1,280/1,280 + 100/100. A negative control behaves (½ vs 0.6, "Evelyn" vs "Bob", 10 vs 11 are
  rejected).
- MATH contamination probe (greedy continuation of the first half of a problem, 32 tokens, verbatim = exact):
  - 1.7B: 2/50 MATH-500 problems (both formula-pattern continuations, e.g. `\frac{1}{c} + \frac{1}{d}`), 0/50 train;
  - 8B: 0/50 and 0/50;
  - mean prefix match .09–.20.
- BCB: references pass 3/3 runs for **1,126/1,140** tasks. The 14 dropped tasks:
  - 6 timeouts: tensorflow/keras tasks whose threads cannot start under the benchmark's 30 GB address-space limit,
    plus others;
  - 6 fail in every run: root-permission tests, a numba import, network;
  - 2 flaky.
- BCB: all train/val gold targets pass the generation scorer path, 564/564 + 62/62.
- BCB split, final:
  - eval 500 tasks / 96 groups (largest 47), val 62 / 13, train 564 / 46.
  - Eval library mix:
    - 90 tasks whose specific library is unseen in the train groups (bs4 12, dateutil 11, pytz 9, cv2 8, statsmodels 7,
      django 6, …);
    - 242 core-stack tasks (pandas / numpy / matplotlib + stdlib);
    - 168 stdlib-only tasks.
    - Eval uses sklearn / scipy / seaborn 0%, train 26% / 15% / 12%.
  - 16 eval tasks' specific library also appears in some train task as a non-key library.
  - Val is mostly stdlib-only (55/62).

**Pilot** (first 50 eval items = uniform sample, seed 0, first pass 1,024 / retry 4,096; `tools/b2_pilot.py`):

| bench | A 1.7B | B 8B | Bq | B − A [95% CI] | first-pass OOB A / B | OOB after retry A / B | gen tokens p50 / p95 (B) |
|---|---|---|---|---|---|---|---|
| MATH-500 | .70 | .76 | .00 | +.06 [−.06, +.18] | 32% / 30% | 4% / 6% | 508 / 3,860 |
| BigCodeBench | .40 | .46 | .00 | +.06 [−.06, +.17] (34 groups) | 0% / 2% | 0% / 0% | 500 / 817 |

**Pre-registered go rule (B − A ≥ .08): NOT met on either bench → both stopped at the pilot**, pending the
coordinator's decision. Had MATH gone ahead, the budget rule would have set the first pass to 2,048 (first-pass OOB
> 10%) and the retry to 8,192 (6% of B still out of budget after the retry). BCB's budgets would have stayed
1,024 / 4,096.

**Re-pilot with a generous budget** (the user asked for more answer budget; coordinator 2026-10-16):
- Setup: first pass 4,096, retry 16,384 (capped at the context), A and B, seed 0, the first 200 eval items (a uniform
  sample, a superset of the 50 above).
- The go rule is unchanged: B − A ≥ .08.

| bench | A 1.7B | B 8B | B − A [95% CI] | first-pass OOB A / B | OOB after retry | looped A / B | gen tokens p50 / p95 / max (B) |
|---|---|---|---|---|---|---|---|
| MATH-500 | .680 | .840 | **+.160 [+.10, +.22]** (200 problems) | 3% / 1% | 0 / 0 | 0 / 0 | 548 / 2,572 / 6,537 |
| BigCodeBench | .320 | .515 | **+.195 [+.13, +.25]** (72 groups) | 0% / 0% | 0 / 0 | 1% / .5% | 484 / 855 / 1,114 |

**Both pass. Protocol budget for both benches = 4,096 first pass / 16,384 retry** (`MAX_NEW` / `RETRY_MAX_NEW` in
the modules). The seed-0 rows of these 200 items are part of the full seed-0 eval.
- MATH's gap matches the Qwen3 report's non-thinking MATH-500 (73.0 → 87.4).
- The 50-item pilot's +.06 on each bench was sampling noise; for MATH it was also the 1,024 cap (32% of A out of
  budget).
- BCB never needed more than 1,244 tokens, so its budget is not binding.

**Step-3 decisions** (coordinator, 2026-10-16; fixed before any T or FT number):
- 8B seed-0 targets on task train + val use the eval protocol: first pass 4,096 + retry 16,384.
  - T follows the task_stage2 rule: it reads the first-pass file and keeps truncated responses; looped and empty rows
    are dropped.
  - F-KD follows the finished-only rule: unfinished and looped targets are dropped. Counts are reported.
- T = the 1013/1014 task KVLingo recipe unchanged, except trace tokens = the bench's first-pass budget (the DevEval
  rule) = 4,096, which covers whole responses:
  - item cap 1,280 item-views, rank 16, lr 3e-4 constant after 5% warmup, batch 8;
  - early stopping on the task val split (every 5 steps, patience 4);
  - `sweeps/1013_task_math500_kvlingo.json` = rc-b4fb9b1d6e07 (1,280 train / 100 val items, 1.00 passes per item);
  - `sweeps/1013_task_bcb_kvlingo.json` = rc-acb576d4a353 (564 / 62, 2.27 passes per item).
- Arms: A, B, T, F-KD, F1. Eval at k = 4 (seeds 1–4) on the full eval sets, plus seed 0 for the plot.
- The FT lr comes from DevEval CV; the epoch is chosen on the bench's val split by the task metric.

## Thinking-on benches: "FT gold" targets from a frontier model (builder 3): DROPPED by user decision (not run)

**Status (2026-10-16): dropped by user decision (not run).** The thinking-on benches get no purple bar (pink only). No
full generation finished, no target file was published, nothing was trained. Only smoke rows exist (local on the pod,
`/root/b3/or/raw/`); spend $5.56. The code stays committed. The design below is kept as the record.

Written 2026-10-16, before any full-run yield or FT number. Code: `kvt/gold_traces.py` (prompt, budget, judge, keeper,
target file), `tools/ft1015/or_traces.py` (OpenRouter runner), `tests/kvt/test_gold_traces.py`.

**Why.** ZebraLogic, QuALITY, ContractNLI, BAMBOO PaperQA, LongHealth and LongBench v2 have gold LABELS but no gold
reasoning. The purple bar ("fine-tune on gold answers") on these benches = standard off-policy synthetic-data SFT: CE
on a frontier model's real answer (reasoning + answer), rejection-filtered to the gold label (target kind `bigqwen`,
name kept from the first design).

**Teacher (user decision).** `google/gemini-3-flash-preview` (the only "Gemini 3 Flash" id on OpenRouter; newer
3.5–3.8 Flash ids exist), provider pinned to `google-ai-studio` (standard tier, no fallbacks), provider + model id per row.
- Variant A (thinking on, exact eval prompt, the API's reasoning field as `<think>`) was tested first under the
  pre-registered raw check (student tokens of the reasoning ≥ .8 × API reasoning_tokens on ≥ 90% of samples, and a
  continuous chain). It FAILS: without a reasoning request the model does not think (reasoning_tokens 0, no text);
  with `effort: high` the field is a summary (ratio .25–.31, 0% of samples ≥ .8, 5–18 bold "**Analyzing …**" headings
  per sample).
- **Variant B (used):** thinking at the minimum (`reasoning.effort = minimal`; measured reasoning_tokens = 0), the
  reasoning field is never read, and the model writes its reasoning VISIBLY. Prompt = the eval's thinking-on user turn
  verbatim (incl. its `Answer: X` instruction) + this fixed suffix (teacher only; the student trains on the eval prompt):
  `\n\nWrite out your complete step-by-step reasoning first. Then end your response with one final line of the form
  "Answer: X" (X = the letter of the correct option) and nothing after it.`
- Split: answer = the LAST non-empty line of the visible response, which must parse under the eval's own extractor;
  reasoning = everything before it (must be non-empty). Otherwise the sample counts as not finished.

**Items.** Exactly `kvt.taskdata.task_items(bench, "train")`, the task map's train ids: ZebraLogic 465, LongHealth 160,
BAMBOO 67, QuALITY 1,280, ContractNLI 1,280, LongBench v2 15. No val targets: the epoch is selected on val gold labels.

**Sampling.** Gemini 3 defaults t 1.0 / top-p .95 (no top-k on this API; Google advises against t < 1 for Gemini 3),
per-(item, sample) seed. API output cap = the student's budget + 16 + 1,024.

**Budget.** The student's thinking-on protocol is 4,096 first pass + out-of-budget retry at min(8,192, 32,768 −
prompt). A trace is kept only if its student token ids (Qwen3 tokeniser, `<|im_end|>` included) fit that retry budget.
LongBench v2's long prompts leave 938–8,192 tokens.

**Rejection rule.** 2 samples per item; 2 more only for items without a keeper (at most 4). Keeper = the SHORTEST
sample that finished (API stop + the split above), is correct under the bench's own extractor + check
(`<bench>_task_train`: last `Answer: X` after `</think>`) against the gold letter, and fits the budget. Ties → lower
sample index. Items without a keeper are dropped from training (reported per bench as the yield).

**Target text.** `<think>\n{visible reasoning}\n</think>\n\n{answer line}<|im_end|>`, the 1.7B's thinking-on format
(the 8B's generated ids retokenise from their text exactly, 300/300 on ZebraLogic train), stored with `gen_ids`.

**Cost.** Go if the projection ≤ $150; hard cap $200 including all smoke spend.

**Reported per bench.** Yield (keepers / train ids), keeper length distribution, correct rate per sample, cost.

**Amendment (user decision, 2026-10-16 ~22:30 UTC; before any T-1024 number).** All task maps use trace tokens 1,024,
the 1013 convention. Headline T = the 1,024-token refit:
- `sweeps/1015_task_math500_t1024.json` = rc-cdb7968ee8e1;
- `sweeps/1015_task_bcb_t1024.json` = rc-3301dd41ada8.

One knob changes vs the 4,096 maps: `trace_tokens` 4,096 → 1,024, plus the coupled `continuation`, which is the same
value by construction in kvt.task_configs. The targets are the same 8B seed-0 responses (their first 1,024 tokens); the
item cap, early stopping and lr are unchanged. The 4,096-token maps (rc-b4fb9b1d6e07 / rc-acb576d4a353) are reported
as a labelled one-knob side contrast, "T trace 4,096", with a paired CI vs T. The MATH-500 A/B/T numbers posted
earlier used the 4,096 map.

## MATH-500 and BigCodeBench (builder 2): results

**Protocol.**
- Pre-registered above, with the amendments. Thinking off; first pass 4,096 tokens, retry 16,384.
- k = 4 (sampling seeds 1–4) on all 500 eval items. Paired 95% CIs from a 10,000-resample cluster bootstrap: MATH
  clusters are problems, BCB clusters are the 96 library groups.
- T = the task KVLingo map with trace tokens 1,024: MATH rc-cdb7968ee8e1, BCB rc-3301dd41ada8.
- FT = full fine-tuning of the 1.7B with builder 1's standardised recipe:
  - lr fixed from the DevEval repo-CV (F-KD 5e-6, F1 1e-5), eff. batch 16, 3 epochs;
  - the epoch is chosen on the bench's val split by the task metric at k = 2;
  - training ids = the map's train ids; F-KD trains on the 8B's finished responses only.
- Scorer keys: `math500-score-v1+env-9899c2d7a885`, `bcb-score-v1+env-31ee2bc7f098` (one uniform BCB pass after the
  worker change).
- T's metadata: `distill_trace_tokens` 1,024; the traces are the seed-0 first-pass (4,096-budget) 8B responses
  (`math500_task_train/native/8B/full-5c7f10935a.jsonl`; mean 587 trace tokens used).

**Targets.**
- MATH 8B seed-0 train responses: 32 / 1,280 out of budget and 9 looped at the first pass; after the retry 14 looped,
  0 out of budget.
  - T keeps the 32 truncated first-pass rows and drops the looped ones.
  - F-KD trains on 1,266 / 1,280 finished responses; F1 on all 1,280 gold solutions.
- BCB: 563 / 564 train and 62 / 62 val responses finished; 1 looped. F-KD trains on 563 / 564, F1 on all 564 gold
  functions.

**Val selection** (k = 2):

| bench | config | ep1 | ep2 | ep3 | selected |
|---|---|---|---|---|---|
| MATH (100 problems) | F-KD | .680 | .705 | **.755** | ep3 |
| MATH (100 problems) | F1 (gold) | **.325** | .305 | .320 | ep1 |
| BCB (62 items) | F-KD | .347 | **.371** | .306 | ep2 |
| BCB (62 items) | F1 (gold) | .315 | .363 | **.371** | ep3 |

### MATH-500 (500 problems; math_verify of the last box)

| arm | k | accuracy [95% CI] | − A | − T [95% CI] | gap closed | mean gen tokens |
|---|---|---|---|---|---|---|
| A, 1.7B | 4 | .721 [.686, .754] | — | −.082 [−.108, −.057] | — | 818 |
| B, 8B | 4 | .843 [.816, .870] | +.122 [+.098, +.147] | +.040 [+.020, +.060] | 100% | 844 |
| **T**, task map (T 1,024) | 4 | **.803 [.772, .832]** | +.082 [+.057, +.108] | — | **67% [51%, 83%]** | 844 |
| T trace 4,096 (side contrast) | 4 | .798 [.768, .827] | +.077 | −.004 [−.021, +.011] (tie) | 64% | 840 |
| **F-KD** ep3 (val-selected) | 4 | **.735 [.702, .766]** | +.013 [−.005, +.033] | **−.069 [−.093, −.043]** | 11% | 948 |
| **F1** gold ep1 (val-selected) | 4 | **.293 [.263, .325]** | −.427 | **−.509 [−.544, −.475]** | — | 252 |

- Seed 0, the plot sample: A .712, B .842, 4B native .852, Bq .002, T .794, F-KD .724, F1 .326. G2n8 (Why session)
  .816.
- Pre-registered verdicts: F-KD − T and F1 − T both have CI < 0, so **transfer is better**.
- **Why F1 collapses.** The hendrycks gold solutions are terse: mean 225 tokens per target (median 156), against
  about 830 for the 8B's responses. F1 learns that style: 252 generated tokens per answer, against 818–948 for the
  other arms. With much less step-by-step work it falls from .721 to .293 (seed 0 .326). It also misses the box more
  often (86 no-box answers out of 2,000, against 0–2 for the other arms). On held-out gold text its CE drops 2.12 → .67,
  so it did learn the targets; the collapse is a style effect, not a training failure. BCB gold targets are whole
  reference functions (mean 417 tokens); F1 there writes shorter code (398 vs 502–548 tokens) and ties A.
- **Mechanism.** Val KL(8B ‖ model) over the first 1,024 tokens of the 8B's val responses (98 items, `kvt.sft_small
  eval-loss`; T = its early-stopping best on the same val responses, .0146):

  | model | KL |
  |---|---|
  | base 1.7B | .111 |
  | F-KD ep1 / 2 / 3 | .069 / .071 / .074 |
  | F1 | .373 |

  **R = .074 / .0146 = 5.1×** (DevEval 2.9×, QMSum 1.17×).

**Outcome counts** (k = 4, 2,000 samples per arm):

| arm | first-pass out of budget (retried) | looped after retry | out of budget after retry | no box |
|---|---|---|---|---|
| A | 34 | 15 | 0 | 0 |
| B | 46 | 16 | 6 | 0 |
| T | 61 | 26 | 2 | 0 |
| T trace 4,096 | 66 | 35 | 2 | 0 |
| F-KD | 89 | 45 | 5 | 2 |
| F1 | 30 | 62 | 5 | 86 |

### BigCodeBench (500 tasks / 96 library groups; the benchmark's unit tests)

| arm | k | pass@1 [95% CI] | − A | − T [95% CI] | gap closed | mean gen tokens | TimeOut |
|---|---|---|---|---|---|---|---|
| A, 1.7B | 4 | .305 [.265, .344] | — | −.141 [−.177, −.104] | — | 548 | .35% |
| B, 8B | 4 | .496 [.447, .541] | +.191 [+.153, +.227] | +.050 [+.027, +.074] | 100% | 515 | 0 |
| **T**, task map (T 1,024) | 4 | **.446 [.399, .489]** | +.141 [+.104, +.177] | — | **74% [62%, 85%]** | 541 | .20% |
| T trace 4,096 (side contrast) | 4 | .453 [.407, .494] | +.147 | +.006 [−.011, +.022] (tie) | 77% | 520 | .10% |
| **F-KD** ep2 (val-selected) | 4 | **.305 [.261, .346]** | −.001 [−.027, +.024] | **−.141 [−.184, −.099]** | 0% | 502 | .50% |
| **F1** gold ep3 (val-selected) | 4 | **.285 [.246, .328]** | −.020 [−.048, +.014] | **−.161 [−.202, −.115]** | −10% | 398 | .20% |

- Seed 0: A .308, B .492, 4B native .438, Bq .002, T .464, F-KD .336, F1 .292. G2n8 (Why session; rescored under the
  current key in the local mirror) .460.
- Pre-registered verdicts: both FT arms have CI < 0 vs T, so **transfer is better**.
- **Mechanism.** Val KL(8B ‖ model), first 1,024 tokens, 62 items:

  | model | KL |
  |---|---|
  | base | .256 |
  | F-KD ep1 / 2 / 3 | .112 / .111 / .115 |
  | F1 | .302 |
  | T (early-stopping best) | .0336 |

  **R = .111 / .0336 = 3.3×.**
- Outcome counts (k = 4, 2,000 samples per arm): out of budget after retry 0 for every arm; looped A 6, B 4, T 23,
  T trace 4,096 21, F-KD 11, F1 8; no `no_code` replies.
- The eval excludes the big-library groups (sklearn, scipy, seaborn and the core-matplotlib group are train-only), so it
  measures unseen, rarer libraries plus core-stack / stdlib tasks. As on DevEval, FT does not move unseen-group
  performance off the 1.7B, while T keeps three quarters of the 8B's gain.

### Reading (builder 2 benches)

- Both new long-generation benches behave like DevEval, not QMSum.
- T closes 67% (MATH) and 74% (BCB) of the 1.7B→8B gap.
- Every FT arm is clearly below T: F-KD −.069 / −.141; gold F1 is worse still.
- The KL ratio R (5.1×, 3.3×) sits with DevEval (2.9×), far from QMSum (1.17×). The map gets much closer to the 8B than
  fine-tuning can, and that is where transfer wins.
- Trace length 4,096 vs 1,024 is a tie on both benches.

**Caveats.**
- One training seed per arm. The FT lr was transferred from DevEval, not tuned per bench.
- MATH train/test are public and likely seen in pretraining. The contamination probe found 2 / 50 (1.7B) and 0 / 50
  (8B) verbatim continuations, both formula patterns.
- BCB val is mostly stdlib-only (55 / 62), unlike the eval mix.
- The 4B native is close to or above T (MATH .852, BCB .438 at seed 0; latency not measured).
- BCB runs as root in our harness: 14 / 1,140 references fail and are excluded.

## Thinking-on benches: A + FT distill-8B (builder 1)

### Pre-registration (fixed before any thinking-on FT result was read)

- **Arm.** F-KD only (the "pink" bar): full FT of the 1.7B, CE + full-vocab KL(8B ‖ 1.7B) weight 1, on the 8B's own
  FINISHED thinking-on responses; no gold reasoning traces exist, so no F1 / purple bar (a big-model gold-trace arm was
  dropped by the user).
- **Recipe = the standardised one, unchanged**: lr 5e-6 from the DevEval repo-CV, AdamW wd .01, cosine, 5% warmup,
  3 epochs (a checkpoint each), eff. batch 8 (< 500 items) / 16, micro-batch 1, no truncation, completion-only loss.
  Long answers: CE / KL computed in 4,096-row blocks (checkpointed; the GPU check against the unchunked path matched to
  1e-6); teacher = the 8B, its final hidden states memoised in host RAM (exact logits = lm_head of the stored rows).
- **Targets.** The 8B's seed-0 responses at the eval protocol (thinking on, first pass 4,096, out-of-budget retry 8,192,
  merged), generated fresh on the task's train + val items with the token ids saved (`KVT_REASON_SAVE_IDS=1`) and trained
  on as generated, never re-tokenised. Not the map's traces: the maps train on the first 1,024 tokens of an earlier
  seed-0 sample (sampling at 4,096 does not reproduce them: common prefix 8-105 tokens). Target files:
  `reason/<bench>_task_{train,val}/targets/8b_think.jsonl` (+ the native result files with `gen_ids`).
- **Train ids** = the map's train ids minus unfinished 8B responses (after the retry; out of budget or looped).
  Exception found by the audit: LongBench v2 (12 of 15 task items; the map's 13 drop different looped items).
- **Epoch.** On val (gold answer key, the student generating, seeds 1-2, k = 2; ties -> earlier) where val >= 50
  items (ZebraLogic, QuALITY, ContractNLI). BAMBOO / LongHealth / LongBench v2: fixed E* = the modal val-selected epoch
  over ZebraLogic, QuALITY, ContractNLI, DevEval-CV (F-KD) and QMSum (F-KD); ties -> earlier. OOB guard: if the selected
  checkpoint's val out-of-budget rate exceeds the base 1.7B's + 10 points, it is reported as a failure mode (not re-picked).
- **Eval.** The selected checkpoint generates ONE seed-0 sample on the full eval set at the group's budgets (the plot's
  protocol, the same items as the group's A / B / T bars). Paired differences with cluster-bootstrap CIs (10,000 resamples;
  clusters as in the 1013 analyses). k = 1: a CI containing 0 is a tie.
- **Mechanism test (pre-registered by the coordinator).** R = val KL(8B ‖ F-KD selected) / val KL(8B ‖ T) on the same
  first-1,024-token val trace rows T was trained / early-stopped on (`sft_small eval-loss --trace-tokens 1024`; T = its
  card's `kl_selected`). Known before: DevEval 2.9, QMSum 1.17. Prediction: T − F-KD > 0 where R >= 2.5; tie or FT ahead
  where R <= 1.5; positive rank correlation across benches.

### Targets and selection

| bench | train finished / items (map ids) | val finished | val pass (k = 2): ep1 / ep2 / ep3 (A) | epoch |
|---|---|---|---|---|
| ZebraLogic | 300 / 465 (**64.5%**: 165 out of budget at 8,192) | 36 / 52 | .654 / .673 / **.692** (.664) | 3 |
| QuALITY | 1,280 / 1,280 | 99 / 99 | .657 / .702 / **.717** (.687) | 3 |
| ContractNLI | 1,280 / 1,280 | 85 / 85 | .724 / **.747** / .741 (.594) | 2 |
| LongHealth | 159 / 160 | 40 / 40 | (val 40 < 50) | E* = 3 |
| BAMBOO | 66 / 67 (1 looped) | 7 / 7 | (val 7) | E* = 3 |
| LongBench v2 | 12 of 15 task items (map: 13 = 15 minus 2 looped in ITS traces; our 8B sample: 2 looped + 1 out of budget, a different looped set, so 1 FT item is not in the map's set) | 4 / 4 | (val 4) | E* = 3 |

- E* = 3 (votes: ZebraLogic 3, QuALITY 3, ContractNLI 2, DevEval-CV 3, QMSum 3).
- OOB guard: ZebraLogic val out of budget .308 vs base .327; the others ≈ 0. No failure mode.
- Every yield is above the 60% flag; ZebraLogic is the lowest (64.5%).
- Two runs died on a full disk (QuALITY, LongBench v2) and ZebraLogic / ContractNLI were first selected at k = 1 and
  their unselected weights deleted before the k = 2 rule arrived; all four were retrained from scratch (`*_s0b`) and
  selected at k = 2. The k = 1 picks (ep3 / ep3) are not used.

### Results (seed 0, the plot's sample; F-KD checkpoints `th_fkdf_<bench>_lr5e-06_s0[b]-ep<e>`)

| bench | n (clusters) | A | B | T (task map) | **F-KD** | F-KD − T [95% CI] | T − A | F-KD − A | R |
|---|---|---|---|---|---|---|---|---|---|
| ZebraLogic | 200 (200) | .595 | .790 | .790 | .695 | **−.095 [−.155, −.030]** | +.195 | +.100 [+.035, +.165] | 7.06 |
| QuALITY | 500 (50) | .638 | .838 | .720 | .654 | **−.066 [−.112, −.018]** | +.082 | +.016 | 2.16 |
| ContractNLI | 500 (50) | .628 | .758 | .740 | .760 | +.020 [−.008, +.048] (tie) | +.112 | +.132 [+.090, +.172] | 2.64 |
| LongHealth | 200 (10) | .775 | .870 | .780 | .785 | +.005 [−.050, +.055] (tie) | +.005 | +.010 | 1.89 |
| BAMBOO | 84 (22) | .798 | .893 | .881 | .798 | **−.083 [−.148, −.023]** | +.083 | .000 | 1.74 |
| LongBench v2 (12 train items) | 97 (96) | .206 | .454 | .330 | .237 | −.093 [−.198, +.010] (tie) | +.124 | +.031 | 1.40 |

- Outcome counts of F-KD (correct / wrong / looped / out of budget after the retry): ZebraLogic 139 / 2 / 0 / 59 (A:
  119 / 6 / 0 / 75); QuALITY 327 / 167 / 4 / 2; ContractNLI 380 / 120 / 0 / 0; LongHealth 157 / 37 / 5 / 1; BAMBOO
  67 / 17 / 0 / 0; LongBench v2 23 / 70 / 3 / 1.
- KL to the 8B on the val rows (base / F-KD / T): ZebraLogic .281 / .125 / .0177; QuALITY 1.056 / .502 / .233;
  ContractNLI .809 / .234 / .0884; LongHealth .645 / .269 / .142; BAMBOO .785 / .328 / .188; LongBench v2 .841 / .491 / .351.
- Transfer is clearly better on ZebraLogic, QuALITY and BAMBOO; F-KD ties T on ContractNLI and LongHealth (where it
  gains +.132 over A on ContractNLI, the largest FT gain anywhere in 1015); LongBench v2 (12 train items) is a tie at k = 1.

### Mechanism test across all 10 benches

| bench | R | T − F-KD | k |
|---|---|---|---|
| ZebraLogic | 7.06 | +.095 | 1 |
| MATH-500 | 5.1 | +.069 | 4 |
| BigCodeBench | 3.3 | +.141 | 4 |
| DevEval | 3.08 | +.049 | 4 |
| ContractNLI | 2.64 | −.020 (tie) | 1 |
| QuALITY | 2.16 | +.066 | 1 |
| LongHealth | 1.89 | −.005 (tie) | 1 |
| BAMBOO | 1.74 | +.083 | 1 |
| LongBench v2 | 1.40 | +.093 (tie) | 1 |
| QMSum | 1.26 | −.026 | 4 |

- R >= 2.5 → T − F-KD > 0: holds on ZebraLogic, MATH-500, BigCodeBench, DevEval; **fails on ContractNLI** (tie).
- R <= 1.5 → tie or FT ahead: holds (QMSum FT ahead; LongBench v2 tie).
- Rank correlation: **Spearman ρ = .44, one-sided permutation p = .10 (n = 10): not significant.** The four k = 4
  generation benches order perfectly enough (ρ = .80); the thinking-on benches alone do not (ρ = −.09): BAMBOO and
  QuALITY show a clear T edge at R ≈ 2, ContractNLI none at R 2.6.
- Reading: a large R goes with a transfer win in 4 of 5 cases, but R does not rank the benches. On thinking-on QA,
  "the map gets much closer to the 8B than FT can" is not enough on its own to predict the size of transfer's edge.

**Caveats (thinking-on).** One training seed; one eval sample (k = 1) per arm, so ties are wide; the lr is the DevEval
CV pick, not tuned per bench; BAMBOO / LongHealth / LongBench v2 FT use a fixed epoch on tiny data (hatched in the plot);
targets are the 8B's full responses while the maps saw only the first 1,024 trace tokens (by design: FT gets the
strongest target available); ZebraLogic F-KD trains on the 64.5% of puzzles the 8B finishes.
