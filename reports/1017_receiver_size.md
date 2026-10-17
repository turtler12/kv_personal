# 1017: one generic map per receiver size (1.7B → 4B / 8B / 14B / 32B), G2n8-sup1k recipe

*2026-10-17, in progress.* Plan: `/home/xqsun/.claude/plans/snug-imagining-nautilus.md`. Live state / resume commands:
`scratchpads/1017_receiver_state.md`.

**Question.** The source is fixed at Qwen3-1.7B. Does the canonical generic recipe (G2n8-sup1k, `rc-8660e1807241`, 1016)
work for other receiver sizes? How much of each 1.7B → M gap does the map recover?

## 0. Protocol (what is held fixed, what changes)
- **Recipe = `sweeps/1017_receiver_sup1k.json`** (byte-identical to rc-8660e1807241). The only change per receiver is
  the pair (`kvt learn --prefill 1.7B --decode M`).
- **Stage 2 data = the receiver's OWN answers** (user decision) to the same 1,380 `generic-selfstudy-v1` prompts
  (sha256 41ee9cde…). Same per-row thinking flags, sampling (thinking T .6 / top-p .95 / top-k 20; non-thinking
  T .7 / .8 / 20) and per-row seeds (`item_seed(0, str(fit index))`). Continuation 1,024 (turn cap 1,019 thinking-on,
  1,015 thinking-off).
  - These answers are generated once (`tools/gen_policy_answers.py`, the fit's own code path), then cached.
  - Cache: `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/`, with a manifest from
    `tools/policy_answers_manifest.py`.
  - The 8B reference (G2n8-sup1k) used 8B's cap-4,096 turns cut to 1,024. The other receivers sample at cap 1,024
    directly. Token t of a row is drawn from the row's own stream whatever the budget, so the two are the same
    distribution.
- **Couplings forced by the receiver (declared):**
  - the map's output space (layers × 8 KV heads × 128);
  - the relative-depth bands c(t) = t·27/(L−1), with 8 source layers each;
  - the map size (L × 2 matrices of 8,192 → 1,024).
- **Natives reused:**
  - 1.7B and 8B: the 1013 plot rows.
  - 4B: all five core benches already exist under the identical protocol (`--extra-native 4B` rows of the plot).
  - 32B: QuALITY-off 500, LB2-off 97 and ZebraLogic 100 are reused. ZebraLogic is extended to 200 under the same
    result key.
- **Hardware (declared):**
  - 1.7B / 8B natives and the 1013 rows ran on H100. 4B / 32B rows from earlier pods: the GPU is not recorded in the
    rows (the campaign pods were H100).
  - The 8B sup1k map and its evals ran on H200.
  - Everything new here runs on one 4×H200 pod.
- **ZebraLogic sampler mix (declared):**
  - The 1.7B / 8B rows and the first 100 32B rows come from the former static-batch sampler.
  - The 4B / 14B rows and 32B items 100–199 come from the continuous sampler (`continuous-v1`).
  - Both use the same sampling distribution and settings; the random streams differ.

## 1. Natives (Phase 1 readout, 2026-10-17 20:50 UTC)

Five core benches, the plot's own items / prompts / budgets / scorers (`tools/receiver_sweep_table.py`; the same per-item
readers and cluster bootstrap as `plots/1013_p1_accuracy.png`). Clustered 95% CIs; n (clusters) per row.
- **New runs (H200):** 14B on all five benches; 32B DevEval, QMSum and ZebraLogic items 100–199.
- **Reused:** the rest (§0).
- **Scoring:** DevEval under `deveval-score-v2-clean`, QMSum under judge `qmsum-score-v1` (Gemini 2.5 Flash). For
  14B / 32B: 274 / 274 judged, 0 missing.

| eval | n (clusters) | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|---|
| QuALITY, off | 500 (50) | .552 | .706 | .768 | .788 | .812 |
| LongBench v2, off | 97 (96) | .258 | .381 | .443 | .392 | .423 |
| ZebraLogic, on | 200 (200) | .595 | .800 | .790 | .860 | .865 |
| DevEval (pass@1) | 500 (76) | .274 | .356 | .380 | .422 | .456 |
| QMSum (key-fact recall) | 274 (34) | .322 | .380 | .395 | .414 | .429 |

Paired differences (same items, same resamples; * = CI excludes 0):

| eval | 4B − 1.7B | 8B − 4B | 14B − 8B | 32B − 14B | **32B − 8B** |
|---|---|---|---|---|---|
| QuALITY, off | +.154* | +.062* | +.020 [−.010, +.052] | +.024 [−.010, +.058] | **+.044 [+.012, +.076]*** |
| LongBench v2, off | +.124* | +.062 [−.031, +.155] | −.052 [−.135, +.041] | +.031 [−.072, +.135] | −.021 [−.122, +.082] |
| ZebraLogic, on | +.205* | −.010 [−.060, +.040] | +.070 [+.025, +.120]* | +.005 [−.030, +.040] | **+.075 [+.030, +.120]*** |
| DevEval | +.082* | +.024 [−.008, +.055] | +.042 [+.008, +.077]* | +.034 [+.004, +.064]* | **+.076 [+.039, +.114]*** |
| QMSum | +.058* | +.016 [−.012, +.043] | +.019 [−.012, +.051] | +.015 [−.019, +.051] | **+.034 [+.010, +.059]*** |

**Gap to close (M − 1.7B, the denominator of "gap recovered"), all significant:**

| eval | 4B | 8B | 14B | 32B |
|---|---|---|---|---|
| QuALITY, off | +.154 | +.216 | +.236 | +.260 |
| LongBench v2, off | +.124 | +.186 | +.134 | +.165 |
| ZebraLogic, on | +.205 | +.195 | +.265 | +.270 |
| DevEval | +.082 | +.106 | +.148 | +.182 |
| QMSum | +.058 | +.073 | +.092 | +.107 |

**Readout.**
- **Most of the 1.7B → 32B gap is already there at 4B.**
  - The 1.7B → 4B step is the largest one on every bench. It is 45–76% of the 1.7B → 32B gap:
    QuALITY .59, LB2 .75, ZebraLogic .76, DevEval .45, QMSum .54.
  - 8B − 4B is a tie on 4 of 5 benches (QuALITY +.062* is the exception). On ZebraLogic the 4B equals the 8B
    (.800 vs .790).
- **Is 32B much better than 8B? Better, but not by much.**
  - 32B − 8B is +.03 to +.08 and significant on 4 of 5: QuALITY +.044, ZebraLogic +.075, DevEval +.076, QMSum +.034.
  - LB2-off is a tie (−.021).
  - Most of the 8B → 32B gain is already at 14B. 32B − 14B ties on 4 of 5; DevEval +.034* is the exception.
  - So a 32B map has 4–8 points more headroom than an 8B map on DevEval / ZebraLogic / QuALITY. That is a
    wider gap to recover, not a different regime.
- **Gaps are small on QMSum (.06–.11) and LB2 (n 97).** A ratio there will have wide CIs. Gap recovered is
  reported with its CI and is defined only where M − 1.7B is significant, which holds for all 20 cells here.
- **32B letter-mass caveat (thinking off; `reports/1014_8b32b_headroom_and_benchmarks.md` §1.2).**
  - With the raw `…⏎Answer:` cue, the 32B puts only 6–51% of its next-token mass on the option letters; the 8B
    puts 73–96%.
  - Its thinking-off letter scores therefore understate it, most on LongBench v2. Thinking on, 32B scores .526 vs
    .454 for 8B there; thinking off, .423.
  - Read the 32B LB2-off (and to a lesser degree QuALITY-off) native as a floor. The 14B LB2-off dip (.392, a tie
    with 8B at n 97) has not been checked for the same artefact.
- **ZebraLogic halves** (1.7B / 4B / 8B / 14B / 32B):
  - first 100: .630 / .820 / .800 / .880 / .880;
  - items 100–199: .560 / .780 / .780 / .840 / .850.
  - The 32B extension behaves like every other model (the second half is .03–.07 harder). The reused first 100 are
    unchanged (.880, as in 1014).

## 2. Maps (Phase 2–3)

### 2.1 Fits (rc-8660e1807241, `kvt learn --prefill 1.7B --decode M`, H200, answers from the cache)
| receiver | map | held-out KL base → best (step) | stop | stage-2 s / step | notes |
|---|---|---|---|---|---|
| 4B | 72 × (8,192 → 1,024) | .4084 → .1396 (60) | early, step 80 | 10.7 | flat for 4 checks after step 60 |
| 8B (1016) | 72 | — → .10 (≈115) | early | — | reused |
| 14B | 80 | .3184 → .0998 (175) | early, step 195 | 14.4 | |
| 32B | 128 | … | running | 27 | peak 93 GiB allocated |

Code note (declared): the 4B fit ran on the code before 4325b76 (another session's FUSION change: new fields, hashed
only when set). The 14B / 32B fits ran on the code after it. The first 14B attempt crashed at the start of stage 2,
because a mid-run pull changed `kvt/reason.py`'s imports; it was re-run from the shared base cache.

### 2.2 Core 5: map vs natives (paired, clustered; gap recovered = (map − 1.7B) / (M − 1.7B))
| eval | 1.7B | map→4B | 4B | map4B − 1.7B | gap rec. 4B | map→8B | 8B | map8B − 1.7B | gap rec. 8B |
|---|---|---|---|---|---|---|---|---|---|
| QuALITY-off | .552 | .590 | .706 | +.038 [−.012, +.088] | .25 [−.09, .50] | .634 | .768 | +.082* | .38 [.19, .55] |
| LB2-off | .258 | .330 | .381 | +.072 [−.041, +.186] | .58 [−.60, 1.67] | .464 | .443 | +.206* | 1.11 [.68, 2.0] |
| ZebraLogic | .595 | .515 | .800 | −.080 [−.155, .000] | −.39 [−1.03, .00] | .500 | .790 | −.095* | −.49 [−1.08, −.12] |
| DevEval | .274 | .296 | .356 | +.022 [−.013, +.054] | .27 [−.18, .63] | .336 | .380 | +.062* | .59 [.28, .87] |
| QMSum | .322 | .315 | .380 | −.006 [−.036, +.022] | −.11 [−.91, .35] | .316 | .395 | −.006 | −.08 [−.54, .25] |

- **1.7B → 4B ties 1.7B on all five.**
  - It is significantly below the 4B native on four of them (QuALITY −.116, ZebraLogic −.285, DevEval −.060, QMSum
    −.064); LB2 is a tie.
  - ZebraLogic shows the familiar long-reasoning failure: 90 / 200 run out of budget at 8,192 tokens.
- **Recovery is lower at 4B than at 8B** on the benches where both are defined (QuALITY .25 vs .38, DevEval .27 vs
  .59). The CIs overlap.
  - The map costs about as much as at 8B (map − M ≈ −.06 to −.13 on QuALITY / DevEval / QMSum).
  - The 4B's gap over 1.7B is smaller, so less of it is left after that cost.

**1.7B → 14B (core 5):**

| eval | 1.7B | map→14B | 14B | map − 1.7B | map − 14B | gap rec. 14B |
|---|---|---|---|---|---|---|
| QuALITY-off | .552 | .644 | .788 | +.092 [+.042, +.142]* | −.144* | .39 [.21, .54] |
| LB2-off | .258 | .423 | .392 | +.165 [+.051, +.281]* | +.031 | 1.23 [.50, 3.6] |
| ZebraLogic | .595 | .565 | .860 | −.030 [−.100, +.040] | −.295* | −.11 [−.46, .13] |
| DevEval | .274 | .322 | .422 | +.048 [+.011, +.084]* | −.100* | .32 [.09, .52] |
| QMSum | .322 | .348 | .414 | +.026 [+.004, +.047]* | −.066* | .29 [.05, .49] |

### 2.3 Measured prefill cost (fused apply, `tools/receiver_maptime.py`, H200, synthetic ids, median of 10)

All times are ms per 1k context tokens.

| receiver | map params | tokens | 1.7B prefill | fused apply | receiver prefill | speedup (receiver / (1.7B + map)) |
|---|---|---|---|---|---|---|
| 4B | 0.60B | 1k | 18.2 | 5.0 | 27.0 | 1.16× |
| 4B | 0.60B | 8k | 12.1 | 4.6 | 26.9 | 1.61× |
| 14B | 0.67B | 1k | 16.0 | 5.5 | 59.0 | 2.74× |
| 14B | 0.67B | 8k | 12.1 | 5.1 | 62.9 | 3.66× |
