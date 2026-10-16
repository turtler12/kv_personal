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
- Grid: lr {5e-6, 1e-5, 2e-5} × epoch {1, 2, 3}, seed 0, training on the 454 task-train items (32 repos, disjoint from
  the 76 eval repos).

**Gold targets.** Each target is a fenced ```python block holding the question's signature + docstring and the reference
body. Checked on all 520 train + val items:
- the scorer's extractor recovers the reference body's AST for 520/520;
- the harness passes 520/520.

**Selection: oracle, labelled.** Each FT family is represented by its *best config on the eval set*:
- the max over its lr × epoch points, compared on the same 2 samples;
- this inflates FT, which is conservative for any claim in transfer's favour;
- the repo-CV selection of the plan was dropped for GPU time; its partial runs are not used.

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

**Scoring hygiene.** All results were re-scored on one pod (2×H200, 192 cores) under scorer key `deveval-score-v1-pod2`,
at controlled load (4 harness copies × 16 workers).
- Why re-score: the first pod scored under heavy CPU load, and that undercounted passes. The same T file gave 140
  passes there vs 149 here, with 9 flips, all fail → pass (TimeOut or Error → Pass).
- Harness repair: the harness tree restored on the new pod held 1,021 Source_Code files that differed from the pinned
  HF tarball (leftover completions). They were restored from the tarball. After that, gold passes 520/520, and the
  reference check file reproduces the original scores exactly (112/112).
- Harness copies: validated identical to the original under load.
- TimeOut rates: 0–0.8% of samples per arm (table below).
- A low-load re-test of TimeOut rows (`tools/ft1015/rescore_timeouts.py`) is pending.

## DevEval (500 items / 76 repos)

### Main result

Rows are k = 4 unless marked k = 2. Δ columns are paired, with repo-clustered 95% CIs.

| arm | k | pass@1 [95% CI] | − A | − T | gap closed (arm−A)/(B−A) |
|---|---|---|---|---|---|
| A, 1.7B native | 4 | .251 [.214, .288] | — | −.056 [−.085, −.026] | — |
| B, 8B native | 4 | .390 [.339, .440] | +.140 [+.109, +.170] | +.084 [+.058, +.112] | 100% |
| **T**, task KVLingo map (seed 0; seed 1 pending) | 4 | **.306 [.258, .354]** | **+.056 [+.026, +.085]** | — | 40% [21%, 57%] |
| T lr1e-4 / T lr1e-3 | 4 | .307 / .305 | +.057 / +.054 | +.001 / −.001 (ties) | 41% / 39% |
| T-gold | 4 | .306 [.258, .355] | +.056 [+.029, +.082] | +.001 [−.018, +.020] | 40% |
| T-ce | 2 | .285 [.247, .324] | +.035 [+.008, +.061] | −.021 [−.051, +.009] | 25% [6%, 43%] |
| T-filt | — | pending | | | |
| **F-KD oracle** (lr1e-5 ep2; best of 9) | 4 | **.259 [.219, .301]** | +.009 [−.011, +.027] | **−.047 [−.075, −.018]** | 6% [−9%, 18%] |
| **F1 oracle** (lr5e-6 ep1; best of 9) | 2 | **.258 [.217, .301]** | +.007 [−.015, +.030] | **−.048 [−.082, −.013]** | 5% [−12%, 21%] |
| **F1-aug oracle** (lr1e-5 ep3; best of 3) | 2 | **.260 [.214, .308]** | +.009 [−.018, +.037] | **−.046 [−.086, −.005]** | 7% [−13%, 27%] |
| F3 (filtered 8B answers, lr5e-6) | — | pending | | | |
| LoRA r3 / r32 (1013 KL recipe; H100 generations, seed 0 only) | 1 | .264 / .260 | +.013 / +.009 (ties) | −.042 / −.046 | |

Pre-registered comparisons (FT − transfer, margin ±.03):

| FT | transfer | FT − transfer [95% CI] | verdict |
|---|---|---|---|
| F-KD | T | −.047 [−.075, −.018] | **transfer better** |
| F1 | T | −.048 [−.082, −.013] | **transfer better** |
| F1-aug | T | −.046 [−.086, −.005] | **transfer better** |
| F1 | T-ce | −.027 [−.055, +.002] | inconclusive (k = 2; T-ce seeds 3–4 pending) |
| F1-aug | F1 (data contrast) | +.002 [−.029, +.035] | no gain from 9× data |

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

**D2, in-sample pass@1.** The 454 train items, seed 1.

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
- F1-aug − T upper bound is below 0 (−.046 [−.086, −.005]): **transfer beats even 9×-data gold FT**.
- F1-aug − F1 lower bound is not above 0: **FT is not data-limited** at this scale.

### Where the edge comes from

**H1, whose decoder.** Items are split by native A / B on sampling seeds 1–2 (pass = mean ≥ .5). A and B are reported on
the disjoint seeds 3–4, so there is no regression to the mean. T and F-KD use all their own samples.

| stratum | items | A | B | T | F-KD | F-KD − T [95% CI] | gap closed by T |
|---|---|---|---|---|---|---|---|
| B-only (8B passes, 1.7B fails) | 90 | .078 | .783 | .431 | .206 | **−.225 [−.316, −.131]** | 50% [38%, 62%] |
| A-only | 17 | .647 | .176 | .426 | .382 | −.044 (n = 17: not interpretable) | — |
| both | 125 | .836 | .912 | .778 | .806 | +.028 [−.044, +.102] | — |
| neither | 268 | .006 | .032 | .036 | .014 | −.022 [−.041, −.005] | — |
| interaction, B-only − rest | 500 | | | | | −.217 [−.313, −.121] | |

- Prediction confirmed: FT − T < 0 on B-only items, with the CI excluding 0.
- On the B-only items, T recovers half of the 8B's advantage and FT almost none.
- On "both" items they tie.

**H3, knowledge vs copying.** Items are split at the median share (.33) of reference-body identifiers that do not
appear in the shown context.

| half | items | T − F-KD [95% CI] |
|---|---|---|
| high out-of-context | 227 | +.050 [+.010, +.091] |
| low out-of-context | 273 | +.045 [+.002, +.089] |
| interaction (high − low) | 500 | +.005 [−.058, +.067] |

**Not supported.** T's edge is the same whether or not the needed names are visible in the context.

### Verdict (DevEval)

**Why use the 8B's decode over fine-tuning the 1.7B?** On DevEval, every reasonable way of fine-tuning the 1.7B on the
task leaves it tied with the untuned 1.7B on unseen repositories:
- CE on gold;
- KD on the 8B's own answers (the same teacher, data and loss family as the map);
- 9× more gold data;
- the old LoRA controls.

Each FT family's best config on eval sits about .047 below transfer, and the CIs exclude 0, even though the
best-on-eval selection favours FT.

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
- Latency was not measured: the GPUs were throttled and latency was parked. So "transfer is worth it" is shown for
  accuracy only.
- The 4B reference is parked. Earlier, 4B native scored .356 (old scorer key), above T; this report does not compare
  against it.
- Oracle selection favours FT: max over 9 (F-KD, F1) or 3 (F1-aug) configs at k = 2.
- F1 / F1-aug / T-ce oracle rows are k = 2; their k = 4 follow-ups are queued.
- Single training seed for every FT config.
- T has one finished training seed; seed 1 is pending.
- The synthetic F1-aug items come only from the train repos, with their own docstrings rather than DevEval-written
  requirements.
- Dropped for GPU time: repo-CV selection, F2 LoRA r64, the second extra T seed, val pass@1 of the T lr sweep.

**Pending:** T s1, T-filt, F3, the k = 4 follow-ups (F1 oracle, F1-aug ep3, T-ce), and the low-load TimeOut re-test.

<details><summary>Full FT grid (pass@1, k = 2 except F-KD lr1e-5 / 2e-5 at k = 4; Δ vs T)</summary>

| config | ep1 | ep2 | ep3 |
|---|---|---|---|
| F-KD lr5e-6 | .257 (−.049) | .252 (−.054) | .248 (−.058) |
| F-KD lr1e-5 | .251 (−.056) | .259 (−.047) | .259 (−.048) |
| F-KD lr2e-5 | .242 (−.064) | .242 (−.064) | .251 (−.055) |
| F1 lr5e-6 | .258 (−.048) | .251 (−.055) | .244 (−.062) |
| F1 lr1e-5 | .237 (−.069) | .256 (−.050) | .250 (−.056) |
| F1 lr2e-5 | .217 (−.089) | .208 (−.098) | .226 (−.080) |
| F1-aug lr1e-5 | .256 (−.050) | .247 (−.059) | .260 (−.046) |

Mean generated tokens: F1 / F1-aug ≈ 220, since the gold format has no explanation. F-KD, A, B and T ≈ 430–460.

</details>

<details><summary>TimeOut rates (share of scored samples)</summary>

- A .40%, B .30%, T .40%, T lr1e-4 .70%, T lr1e-3 .80%, T-gold .30%, T-ce .50%.
- F-KD .20–.50%, F1 .10–.20%, F1-aug 0–.10%, LoRA 0–.40%.
- Every arm is below 1%.

</details>

## QMSum

(pending; design: interaction test Δ_DevEval − Δ_QMSum, val-selected epochs)
